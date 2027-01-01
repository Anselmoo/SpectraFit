"""The PDFium page render of the OCR fallback, in a child process.

PDFium is a C library that reads every object of a page, annotations, patterns and inline images
included, which the pdfminer guard never runs. So it never runs in the caller: `render_page`
starts ``python -I -m spectrafit.reading._pdf_render`` (`spectrafit.reading._child.spawn`), sends a
`ChildConfig`, then a `RenderRequest` and the PDF's bytes (never a path), and gets a
`RenderReply` and the page as PNG. One child per render; it exits after its answer.

Limits, each a `PdfProcessError` naming its cause and limit, the child killed and reaped
(`spectrafit.reading._child.supervise`):

- start: the child imports its renderer and reports ready within ``options.start_s``;
- deadline: the render ends within ``options.render_deadline_s`` and before the read's
  wall-clock deadline (``options.deadline_s`` from the start of `read_pdf_tables`); both count
  from before the child starts, so its start is part of them; a read already past its deadline
  starts no child;
- CPU: the child allows itself the seconds left to the deadline plus one (POSIX), so the
  kernel ends a spin even after the caller is gone; on Linux it also gets SIGKILL when the
  caller ends;
- memory: the caller polls the child's resident size and kills it above its ready footprint
  plus the file plus ``options.render_memory_bytes``; a failed poll kills it too. No
  address-space limit is set, because it counts reserved, not used, memory; Windows has no
  bound here;
- reply: a frame larger than `reply_cap` is a protocol failure, checked on its length prefix.

A typed refusal inside the child (an unreadable page, a page over the pixel cap, a missing
extra) comes back as a `Refusal`, a kind and numbers; the caller raises the same class with a
text from its own table (`spectrafit.reading._pdf_refusal.refusal_error`).
"""

import io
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
from spectrafit.reading._pdf_refusal import Refusal, raise_refusal
from spectrafit.reading.pdf_tables import PdfProcessError, PdfTableOptions, ProcessCause

if TYPE_CHECKING:
    import queue
    import subprocess

_CHILD_ARGV: Final = (sys.executable, "-I", "-m", "spectrafit.reading._pdf_render")
_REPLY_CAP: Final = 2**12
_WHAT: Final = "PDF render child"
_DETAIL_MAX: Final = 64


class RenderRequest(BaseModel):
    """The page to render.

    Attributes:
        page (int): 0-based page index.
        resolution (int): Dots per inch.
        max_pixels (int): The pixel cap of the rendered page.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    page: int = Field(ge=0)
    resolution: int = Field(ge=1)
    max_pixels: int = Field(ge=1)


class RenderReply(BaseModel):
    """One answer of the child.

    Attributes:
        status (Literal['ready', 'rendered', 'refused']): What it answers; ``rendered`` is
            followed by one PNG frame.
        refusal (Refusal | None): Why it refused, for ``refused`` only.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: Literal["ready", "rendered", "refused"]
    refusal: Refusal | None = None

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
        reply (RenderReply | None): The last reply; None if the child closed its output.
        png (bytes | None): The page, after a ``rendered`` reply.
        invalid (str | None): What broke the protocol, if anything.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    reply: RenderReply | None = None
    png: bytes | None = None
    invalid: str | None = None


def reply_cap(max_pixels: int) -> int:
    """Return the largest PNG frame accepted: four bytes a pixel plus 1 MiB.

    Args:
        max_pixels (int): The pixel cap.

    Returns:
        int: The cap in bytes.
    """
    return 4 * max_pixels + 2**20


def _refused(refusal: Refusal) -> bytes:
    """Encode a refusal reply.

    Args:
        refusal (Refusal): Why.

    Returns:
        bytes: The JSON frame.
    """
    return RenderReply(status="refused", refusal=refusal).model_dump_json().encode()


def _identifier(name: str) -> str:
    """Return a class name as the `Refusal` detail accepts it, or empty if it is none.

    Args:
        name (str): The class name.

    Returns:
        str: The name, or ``""``.
    """
    return name if name.isidentifier() and name.isascii() and len(name) <= _DETAIL_MAX else ""


def _render(data: bytes, request: RenderRequest) -> list[bytes]:
    """Render one page in the child and encode it as PNG.

    Args:
        data (bytes): The PDF bytes.
        request (RenderRequest): The page and its caps.

    Returns:
        list[bytes]: The reply frame, and the PNG after a ``rendered`` reply.

    Raises:
        MemoryError: Passed on, so the child exits with `EXIT_MEMORY`.
    """
    from pdfplumber.display import get_page_image  # noqa: PLC0415  # after the limits

    page = request.page + 1
    try:
        image = get_page_image(io.BytesIO(data), None, request.page, request.resolution, None)
    except MemoryError:
        raise  # the caller reports a memory breach, not an unreadable page
    except Exception as error:  # noqa: BLE001  # untrusted bytes: every renderer failure is typed
        detail = _identifier(type(error).__name__)
        return [_refused(Refusal(kind="render_unreadable", page=page, detail=detail))]
    pixels = image.width * image.height
    if pixels > request.max_pixels:
        return [_refused(Refusal(kind="render_pixels", page=page, value=pixels))]
    png = io.BytesIO()
    image.save(png, "PNG")
    return [RenderReply(status="rendered").model_dump_json().encode(), png.getvalue()]


def _load() -> bytes | None:
    """Import the renderer after the limits are set.

    Returns:
        bytes | None: A refusal frame if the ``pdf`` extra is missing, else None.
    """
    try:
        import pdfplumber.display  # noqa: F401, PLC0415  # imported after the limits
    except ImportError:
        return _refused(Refusal(kind="extra_missing"))
    return None


def _answer(request: bytes, data: bytes) -> list[bytes]:
    """Answer one render request.

    Args:
        request (bytes): The `RenderRequest` frame.
        data (bytes): The PDF bytes.

    Returns:
        list[bytes]: The reply frames.
    """
    return _render(data, RenderRequest.model_validate_json(request))


def main() -> int:
    """Serve one render.

    Returns:
        int: 0 at the end; `EXIT_MEMORY` (by ``os._exit``) out of memory.
    """
    return serve(RenderReply(status="ready").model_dump_json().encode(), _load, _answer)


def _reply(stream: IO[bytes], cap: int) -> RenderReply | None:
    """Read and validate one reply frame.

    Args:
        stream (IO[bytes]): The child's stdout.
        cap (int): The frame cap.

    Returns:
        RenderReply | None: The reply; None at the end of the output.
    """
    body = read_frame(stream, cap)
    return None if body is None else RenderReply.model_validate_json(body)


def _exchange(
    process: "subprocess.Popen[bytes]",
    frames: tuple[bytes, ...],
    cap: int,
    ready: "queue.Queue[int | None]",
) -> _Outcome:
    """Talk to the child (runs in a thread): config, ready, request and bytes, reply and PNG.

    Args:
        process ('subprocess.Popen[bytes]'): The child.
        frames (tuple[bytes, ...]): The config, the request and the PDF bytes.
        cap (int): The largest PNG frame.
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
        reply = _reply(pipe_out, _REPLY_CAP)
        if reply is None or reply.status != "ready":
            return _Outcome(reply=reply)
        ready.put(rss_bytes(process.pid))
        write_frames(pipe_in, frames[1:])
        reply = _reply(pipe_out, _REPLY_CAP)
        rendered = reply is not None and reply.status == "rendered"
        png = read_frame(pipe_out, cap) if rendered else None
    except (FrameOverCapError, ValidationError):  # an oversized frame, or a reply not valid
        return _Outcome(invalid=f"a reply that is over its cap ({cap} bytes) or not valid")
    except OSError:
        return _Outcome()
    return _Outcome(reply=reply, png=png)


def render_page(raw: bytes, index: int, options: PdfTableOptions, deadline: float) -> bytes:
    """Render one page in a child process and return it as PNG.

    Args:
        raw (bytes): The PDF bytes.
        index (int): 0-based page index.
        options (PdfTableOptions): Resolution, pixel cap, start budget and memory.
        deadline (float): The read's deadline on the ``time.monotonic`` clock.

    Returns:
        bytes: The PNG. A child that does not start in time, passes the deadline, its CPU or
            memory limit, crashes or breaks the protocol raises `PdfProcessError`; a refusal of
            the child is raised as its class: `ReadError` (an unreadable page),
            `PdfTooLargeError` (past the pixel cap) or `PdfExtraMissingError`.

    Raises:
        PdfProcessError: If the deadline has passed before the child starts (cause
            ``deadline``; no child is started).
    """
    deadline = min(deadline, time.monotonic() + options.render_deadline_s)
    seconds = deadline - time.monotonic()
    if seconds <= 0:
        cause: ProcessCause = "deadline"
        late = f"the read passed its deadline of {options.deadline_s:g} s"
        raise PdfProcessError(cause, f"{late} before page {index + 1}", "raise deadline_s")
    cpu = cpu_budget(seconds)
    config = ChildConfig(file_bytes=len(raw), cpu_seconds=cpu, parent_pid=os.getpid())
    request = RenderRequest(
        page=index, resolution=options.resolution, max_pixels=options.max_pixels
    )
    frames = (config.model_dump_json().encode(), request.model_dump_json().encode(), raw)
    watch = Watch(
        what=_WHAT,
        start_s=options.start_s,
        deadline=deadline,
        deadline_text=f"its deadline ({options.render_deadline_s:g} s, or the read's deadline)",
        memory=len(raw) + options.render_memory_bytes,
        cpu=cpu,
    )
    cap = reply_cap(options.max_pixels)
    process = spawn(_CHILD_ARGV)
    try:
        outcome = supervise(process, lambda ready: _exchange(process, frames, cap, ready), watch)
        reply = outcome.reply
        if outcome.invalid is not None:
            halt(process, "protocol", f"the {_WHAT} sent {outcome.invalid}")
        if reply is None:
            ended(process, watch)
        if reply.refusal is not None:
            raise_refusal(reply.refusal, options)
        if reply.status != "rendered" or outcome.png is None:
            halt(process, "protocol", f"the {_WHAT} sent {reply.status!r} without a page")
    except ChildStopError as stopped:
        step = "check the file, or raise the PdfTableOptions limit named in the message"
        raise PdfProcessError(stopped.cause, stopped.problem, step) from None
    else:
        return outcome.png
    finally:
        stop(process)


if __name__ == "__main__":
    sys.exit(main())
