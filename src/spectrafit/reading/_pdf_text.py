"""The pdfminer text layer of a PDF, read in a child process.

pdfminer is pure Python and has loops no hook reaches: a reference to itself, a page tree that
names itself, a decode parameter or a font range that asks for GBs. So it never parses in the
caller: `read_text_layer` starts
``python -I -m spectrafit.reading._pdf_text`` (`spectrafit.reading._child.spawn`), sends a
`ChildConfig`, then a `TextRequest` (the caller's options and the seconds left to the read's
deadline) and the PDF's bytes, and gets a `TextReply` and one `PageTable` frame per page. The
guard (`spectrafit.reading._pdf_guard.read_text`) runs unchanged inside the child, with its own
budgets and its own deadline checks, so a cooperative refusal keeps its typed message.

The child also builds each page's table from its glyphs (`page_table`, with
`spectrafit.reading.pdf_tables._text_table`), so the glyphs never cross; the memory is the child's,
under its limit. A page frame holds the table, whether the page has text and what marks it as a
scan; a table over the cell cap is the refusal ``cells`` with the count and the page. The child
adds up the cells of the tables as it builds them, page by page; the page whose table takes the
total over ``options.max_document_cells`` is the refusal ``document_cells`` with the total and that
page, so the caller never receives more cells than the cap.

Limits of the child, each a `PdfProcessError` naming its cause, the child killed and reaped
(`spectrafit.reading._child.supervise`):

- start: the child imports pdfminer and reports ready within ``options.start_s``;
- deadline: the caller kills it `GRACE_S` after the read's deadline, so the guard's own
  deadline refusal arrives first wherever pdfminer lets it run; a read already past its
  deadline starts no child;
- CPU: the seconds left to that kill plus one (POSIX), so a spin ends even after the caller is
  gone; on Linux it also gets SIGKILL when the caller ends;
- memory: its ready footprint plus the file plus ``options.text_memory_bytes`` (Linux and
  macOS; Windows has no bound here);
- reply: the reply frame is capped at `_REPLY_CAP`, a page frame at `page_cap` (sized from
  ``options.max_items`` and ``options.max_cells``), the page count at ``options.max_pages``; a
  frame over its cap is a protocol failure, checked on its length prefix.

A refusal of the guard comes back as a `Refusal`; the caller raises its class with a text from
its own table (`spectrafit.reading._pdf_refusal.refusal_error`). Out of memory the child exits
with `EXIT_MEMORY`; too deep a recursion is the refusal ``nesting``, any other exception of
pdfminer the refusal ``unreadable``.
"""

import os
import sys
import time
from typing import IO, TYPE_CHECKING, Final, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from spectrafit.reading._child import (
    ChildConfig,
    ChildStopError,
    Watch,
    cpu_budget,
    ended,
    halt,
    read_frame,
    rss_bytes,
    serve,
    spawn,
    stop,
    supervise,
    write_frames,
)
from spectrafit.reading._files import FrameOverCapError
from spectrafit.reading._pdf_refusal import GuardRefusal, Refusal, raise_refusal
from spectrafit.reading.pdf_tables import (
    MAX_PDF_PAGES_CEILING,
    PdfProcessError,
    PdfTable,
    PdfTableOptions,
    ProcessCause,
    _Images,
    _Piece,
    _text_table,
)

if TYPE_CHECKING:
    import queue
    import subprocess

_CHILD_ARGV: Final = (sys.executable, "-I", "-m", "spectrafit.reading._pdf_text")
_WHAT: Final = "PDF text child"
_REPLY_CAP: Final = 2**12
_INVALID: Final = "a frame that is over its cap or not valid"

GRACE_S: Final = 0.5
"""Seconds past the read's deadline before the caller kills the text child: time for the
guard's own deadline refusal to arrive."""

ITEM_BYTES: Final = 512
"""Bytes one glyph of a page may add to its frame on average: its text, which a cell holds
once in its text and may repeat in its unit and footnotes, JSON-escaped."""

CELL_BYTES: Final = 512
"""Bytes one cell of a page frame may take besides the glyph text: its JSON keys, numbers and
reason."""

_INF_NAN: Final = ConfigDict(frozen=True, extra="forbid", ser_json_inf_nan="constants")


class PageText(BaseModel):
    """The text layer of one page and what marks it as someone else's OCR.

    Coordinates are PDF points from the top left, as those of the pieces. A coordinate that
    overflows is infinite and crosses the process boundary as such.

    Attributes:
        index (int): 0-based page index.
        width (float): CropBox width in points.
        height (float): CropBox height in points.
        pieces (list[_Piece]): The characters, blanks left out, each marked hidden or not.
        images (list[tuple[float, float, float, float]]): ``(x0, top, x1, bottom)`` of every
            image drawn on the page.
        unknown_image (bool): An image had no finite box, so it may cover any cell.
        image_cover (float): Share of the CropBox covered by the union of the largest images.
    """

    model_config = _INF_NAN

    index: int = Field(ge=0, le=MAX_PDF_PAGES_CEILING)
    width: float
    height: float
    pieces: list[_Piece]
    images: list[tuple[float, float, float, float]]
    unknown_image: bool
    image_cover: float


class TextLayer(BaseModel):
    """The text layer of every page and how the page tree's leaves compare with the pages.

    Attributes:
        pages (list[PageText]): One entry per page, in pdfminer's order.
        leaves (int): Nodes of the page tree without kids, the pages PDFium counts.
        leaves_match (bool): The leaves are pdfminer's pages, the same objects in the same
            order; else PDFium may render a page the guard never read.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    pages: list[PageText]
    leaves: int = Field(ge=0)
    leaves_match: bool


class PageTable(BaseModel):
    """What the text child found on one page: its table and what decides OCR.

    Attributes:
        index (int): 0-based page index.
        width (float): CropBox width in points.
        height (float): CropBox height in points.
        has_text (bool): The page has a text layer (a glyph that is not blank).
        unknown_image (bool): An image had no finite box, so it may cover any cell.
        image_cover (float): Share of the CropBox covered by the union of the largest images.
        table (PdfTable | None): The table of the text layer, its cells flagged one by one;
            None without one.
    """

    model_config = _INF_NAN

    index: int = Field(ge=0, le=MAX_PDF_PAGES_CEILING)
    width: float
    height: float
    has_text: bool
    unknown_image: bool
    image_cover: float
    table: PdfTable | None


class TableLayer(BaseModel):
    """The page tables of every page and how the page tree's leaves compare with the pages.

    Attributes:
        pages (list[PageTable]): One entry per page, in pdfminer's order.
        leaves (int): Nodes of the page tree without kids, the pages PDFium counts.
        leaves_match (bool): The leaves are pdfminer's pages, the same objects in the same
            order; else PDFium may render a page the guard never read.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    pages: list[PageTable]
    leaves: int = Field(ge=0)
    leaves_match: bool


class TextRequest(BaseModel):
    """What the child reads the bytes with.

    Attributes:
        options (PdfTableOptions): The caller's caps.
        seconds (float): Seconds left to the read's deadline when the request was sent.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    options: PdfTableOptions
    seconds: float = Field(gt=0)


class TextReply(BaseModel):
    """One answer of the child.

    Attributes:
        status (Literal['ready', 'read', 'refused']): What it answers; ``read`` is followed by
            ``pages`` page frames.
        refusal (Refusal | None): Why it refused, for ``refused`` only.
        pages (int): The page frames that follow a ``read`` reply.
        leaves (int): The leaves of the page tree.
        leaves_match (bool): The leaves are the pages.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: Literal["ready", "read", "refused"]
    refusal: Refusal | None = None
    pages: int = Field(default=0, ge=0, le=MAX_PDF_PAGES_CEILING)
    leaves: int = Field(default=0, ge=0, le=MAX_PDF_PAGES_CEILING + 1)
    leaves_match: bool = True

    @model_validator(mode="after")
    def _refusal_with_refused(self) -> Self:
        """Require a refusal exactly for ``refused``.

        Returns:
            Self: The reply.

        Raises:
            ValueError: If status and refusal disagree.
        """
        if (self.status == "refused") != (self.refusal is not None):
            problem = f"a {self.status!r} reply with refusal {self.refusal!r}"
            raise ValueError(problem)
        return self


class _Outcome(BaseModel):
    """What the exchange thread got.

    Attributes:
        reply (TextReply | None): The last reply; None if the child closed its output.
        layer (TableLayer | None): The page tables, after a ``read`` reply and all its pages.
        invalid (str | None): What broke the protocol, if anything.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    reply: TextReply | None = None
    layer: TableLayer | None = None
    invalid: str | None = None


def page_cap(max_items: int, max_cells: int) -> int:
    """Return the largest page frame accepted: `ITEM_BYTES` per item, `CELL_BYTES` per cell, 64 KiB.

    The glyphs of a table's cells are at most the page's items, and its cells at most the cap.

    Args:
        max_items (int): The layout-item cap of a page.
        max_cells (int): The cell cap of a table.

    Returns:
        int: The cap in bytes.
    """
    return ITEM_BYTES * max_items + CELL_BYTES * max_cells + 2**16


def page_table(page: PageText, options: PdfTableOptions) -> PageTable:
    """Build the frame of one page from its text layer: the table and what decides OCR.

    Args:
        page (PageText): The page as the guard read it.
        options (PdfTableOptions): The cell cap.

    Returns:
        PageTable: The page's frame.

    Raises:
        GuardRefusal: Kind ``cells``, with the count and the page, for a table over the cap.
    """
    images = _Images(boxes=tuple(page.images), unknown=page.unknown_image)
    table, cells = _text_table(page.pieces, page.index + 1, images, options.max_cells)
    if cells:
        raise GuardRefusal(Refusal(kind="cells", value=cells, page=page.index + 1))
    return PageTable(
        index=page.index,
        width=page.width,
        height=page.height,
        has_text=bool(page.pieces),
        unknown_image=page.unknown_image,
        image_cover=page.image_cover,
        table=table,
    )


def read_tables(data: bytes, options: PdfTableOptions, deadline: float) -> TableLayer:
    """Read the text layer under the guard and build every page's table, as the child does.

    Args:
        data (bytes): The PDF bytes.
        options (PdfTableOptions): The caps.
        deadline (float): The read's deadline on the ``time.monotonic`` clock.

    Returns:
        TableLayer: The page tables and the page tree's leaves.

    Raises:
        GuardRefusal: Kind ``document_cells``, with the running total and the page, when the
            cells of the tables up to a page exceed ``options.max_document_cells``; the guard's
            and `page_table`'s refusals pass through.
    """
    from spectrafit.reading._pdf_guard import read_text  # noqa: PLC0415  # after the limits

    layer = read_text(data, options, deadline)
    pages: list[PageTable] = []
    total = 0
    for text in layer.pages:
        page = page_table(text, options)
        total += 0 if page.table is None else len(page.table.cells)
        if total > options.max_document_cells:
            refusal = Refusal(kind="document_cells", value=total, page=text.index + 1)
            raise GuardRefusal(refusal)
        pages.append(page)
    return TableLayer(pages=pages, leaves=layer.leaves, leaves_match=layer.leaves_match)


def _refused(refusal: Refusal) -> bytes:
    """Encode a refusal reply.

    Args:
        refusal (Refusal): Why.

    Returns:
        bytes: The JSON frame.
    """
    return TextReply(status="refused", refusal=refusal).model_dump_json().encode()


def answer(request: TextRequest, data: bytes) -> list[bytes]:
    """Read the text layer in the child and encode it as frames.

    The deadline restarts from the seconds left when the caller sent the request, so the
    child's start does not count twice.

    Args:
        request (TextRequest): The options and the seconds left.
        data (bytes): The PDF bytes.

    Returns:
        list[bytes]: A ``read`` reply and one `PageTable` frame per page, or a ``refused``
            reply.

    Raises:
        MemoryError: Passed on, so the child exits with `EXIT_MEMORY`.
    """
    deadline = time.monotonic() + request.seconds
    try:
        layer = read_tables(data, request.options, deadline)
    except MemoryError:
        raise
    except GuardRefusal as refused:
        return [_refused(refused.refusal)]
    except RecursionError:
        return [_refused(Refusal(kind="nesting"))]
    except Exception:  # noqa: BLE001  # untrusted bytes: every parser failure is typed
        return [_refused(Refusal(kind="unreadable"))]
    head = TextReply(
        status="read", pages=len(layer.pages), leaves=layer.leaves, leaves_match=layer.leaves_match
    )
    pages = [page.model_dump_json().encode() for page in layer.pages]
    return [head.model_dump_json().encode(), *pages]


def _load() -> bytes | None:
    """Import pdfminer and the guard after the limits are set.

    Returns:
        bytes | None: A refusal frame if the ``pdf`` extra is missing, else None.
    """
    try:
        import spectrafit.reading._pdf_guard  # noqa: F401, PLC0415  # imported after the limits
    except ImportError:
        return _refused(Refusal(kind="extra_missing"))
    return None


def _answer(request: bytes, data: bytes) -> list[bytes]:
    """Answer one request frame.

    Args:
        request (bytes): The `TextRequest` frame.
        data (bytes): The PDF bytes.

    Returns:
        list[bytes]: The reply frames.
    """
    return answer(TextRequest.model_validate_json(request), data)


def main() -> int:
    """Serve one text-layer read.

    Returns:
        int: 0 at the end; `EXIT_MEMORY` (by ``os._exit``) out of memory.
    """
    return serve(TextReply(status="ready").model_dump_json().encode(), _load, _answer)


def _reply(stream: IO[bytes]) -> TextReply | None:
    """Read and validate one reply frame.

    Args:
        stream (IO[bytes]): The child's stdout.

    Returns:
        TextReply | None: The reply; None at the end of the output.
    """
    body = read_frame(stream, _REPLY_CAP)
    return None if body is None else TextReply.model_validate_json(body)


def _pages(stream: IO[bytes], reply: TextReply, options: PdfTableOptions) -> _Outcome:
    """Read the page frames after a ``read`` reply.

    Args:
        stream (IO[bytes]): The child's stdout.
        reply (TextReply): The ``read`` reply.
        options (PdfTableOptions): The page and item caps.

    Returns:
        _Outcome: The layer; a page count over the cap or pages out of order are invalid, a
            cut frame ends with no layer.
    """
    if reply.pages > options.max_pages:
        return _Outcome(invalid=f"{reply.pages} pages, above the cap of {options.max_pages}")
    pages: list[PageTable] = []
    for index in range(reply.pages):
        body = read_frame(stream, page_cap(options.max_items, options.max_cells))
        if body is None:
            return _Outcome()
        page = PageTable.model_validate_json(body)
        if page.index != index:
            return _Outcome(invalid=f"page {page.index + 1} in place of page {index + 1}")
        pages.append(page)
    layer = TableLayer(pages=pages, leaves=reply.leaves, leaves_match=reply.leaves_match)
    return _Outcome(reply=reply, layer=layer)


def _exchange(
    process: "subprocess.Popen[bytes]",
    frames: tuple[bytes, bytes],
    options: PdfTableOptions,
    deadline: float,
    ready: "queue.Queue[int | None]",
) -> _Outcome:
    """Talk to the child (runs in a thread): config, ready, request and bytes, reply and pages.

    Args:
        process ('subprocess.Popen[bytes]'): The child.
        frames (tuple[bytes, bytes]): The config and the PDF bytes.
        options (PdfTableOptions): The caps, sent with the request.
        deadline (float): The read's deadline on the ``time.monotonic`` clock.
        ready ('queue.Queue[int | None]'): Gets the child's resident size once it reports
            ready, before it gets the bytes (None where it cannot be read).

    Returns:
        _Outcome: What the child sent, or why nothing.
    """
    pipe_in, pipe_out = process.stdin, process.stdout
    if pipe_in is None or pipe_out is None:
        return _Outcome()
    try:
        write_frames(pipe_in, frames[:1])
        reply = _reply(pipe_out)
    except (FrameOverCapError, ValidationError):  # an oversized frame, or a frame not valid
        return _Outcome(invalid=_INVALID)
    except OSError:
        return _Outcome()
    if reply is None or reply.status != "ready":
        return _Outcome(reply=reply)
    ready.put(rss_bytes(process.pid))
    seconds = max(deadline - time.monotonic(), 1e-6)
    # Built outside the handlers: a request we cannot build is our bug, not the child's reply.
    request = TextRequest(options=options, seconds=seconds).model_dump_json().encode()
    return _read(pipe_in, pipe_out, (request, frames[1]), options)


def _read(
    pipe_in: IO[bytes], pipe_out: IO[bytes], frames: tuple[bytes, bytes], options: PdfTableOptions
) -> _Outcome:
    """Send the request and the bytes to a ready child and read its reply and pages.

    Args:
        pipe_in (IO[bytes]): The child's stdin.
        pipe_out (IO[bytes]): The child's stdout.
        frames (tuple[bytes, bytes]): The request and the PDF bytes.
        options (PdfTableOptions): The caller's caps.

    Returns:
        _Outcome: What the child sent, or why nothing.
    """
    try:
        write_frames(pipe_in, frames)
        reply = _reply(pipe_out)
        if reply is None or reply.status != "read":
            return _Outcome(reply=reply)
        return _pages(pipe_out, reply, options)
    except (FrameOverCapError, ValidationError):  # an oversized frame, or a frame not valid
        return _Outcome(invalid=_INVALID)
    except OSError:
        return _Outcome()


def read_text_layer(raw: bytes, options: PdfTableOptions, deadline: float) -> TableLayer:
    """Read the text layer of every page and build its table in a child process.

    Args:
        raw (bytes): The PDF bytes, within the byte cap.
        options (PdfTableOptions): The caps, the start budget and the child's memory.
        deadline (float): The read's deadline on the ``time.monotonic`` clock.

    Returns:
        TableLayer: The page tables and the page tree's leaves. A refusal of the guard, of
            the cell cap or of the document cell cap is raised as its class
            (`PdfTooLargeError`, `ReadError`, `PdfProcessError` with cause ``deadline``,
            `PdfExtraMissingError`); a child that
            does not start in time, passes the deadline, its CPU or memory limit, crashes or
            breaks the protocol raises `PdfProcessError` with that cause.

    Raises:
        PdfProcessError: If the deadline has passed before the child starts (cause
            ``deadline``; no child is started).
    """
    seconds = deadline - time.monotonic()
    if seconds <= 0:
        cause: ProcessCause = "deadline"
        late = f"the read passed its deadline of {options.deadline_s:g} s before the text layer"
        raise PdfProcessError(cause, late, "raise PdfTableOptions.deadline_s")
    cpu = cpu_budget(seconds + GRACE_S)
    config = ChildConfig(file_bytes=len(raw), cpu_seconds=cpu, parent_pid=os.getpid())
    watch = Watch(
        what=_WHAT,
        start_s=options.start_s,
        deadline=deadline + GRACE_S,
        deadline_text=f"the read's deadline of {options.deadline_s:g} s",
        memory=len(raw) + options.text_memory_bytes,
        cpu=cpu,
    )
    frames = (config.model_dump_json().encode(), raw)
    process = spawn(_CHILD_ARGV)
    try:
        outcome = supervise(
            process, lambda ready: _exchange(process, frames, options, deadline, ready), watch
        )
        reply = outcome.reply
        if outcome.invalid is not None:
            halt(process, "protocol", f"the {_WHAT} sent {outcome.invalid}")
        if reply is None:
            ended(process, watch)
        if reply.refusal is not None:
            raise_refusal(reply.refusal, options)
        if outcome.layer is None:
            halt(process, "protocol", f"the {_WHAT} sent {reply.status!r} without a text layer")
    except ChildStopError as stopped:
        step = "check the file, or raise the PdfTableOptions limit named in the message"
        raise PdfProcessError(stopped.cause, stopped.problem, step) from None
    else:
        return outcome.layer
    finally:
        stop(process)


if __name__ == "__main__":
    sys.exit(main())
