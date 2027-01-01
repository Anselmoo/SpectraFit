"""The child processes of the PDF reader: hostile PDFs, limits and refusals.

The text layer is read by pdfminer in a child (`spectrafit.reading._pdf_text`), the page render
by PDFium in another (`spectrafit.reading._pdf_render`); both share the frames and limits of
`spectrafit.reading._child`. The hostile PDFs are those of tests/pdf_attacks.py at small sizes.
Each test of one holds every limit but the one it checks generous, so it ends with exactly one
cause; it checks that the caller survives, raises the typed refusal or `PdfProcessError` with
that cause in its time budget, and that every child is reaped. The memory causes need the
resident-size watchdog (Linux and macOS); the CPU limit and the exit codes are POSIX; the
parent-death signal is Linux only, so on macOS it is skipped and reported as not run.
"""

import io
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import suppress
from pathlib import Path
from typing import Final, get_args

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pdfminer.pdfdocument import PDFDocument
from pdfminer.pdfinterp import PDFContentParser
from pdfminer.pdfparser import PDFParser
from pdfminer.pdftypes import PDFObjRef, PDFStream
from pdfminer.psexceptions import PSEOF
from pydantic import ValidationError
from tests.pdf_attacks import (
    ccitt_columns,
    cid_widths,
    glyphs_grid,
    inline_nospace,
    page_loop,
    predictor_columns,
    ref_loop,
    ref_ring,
    tounicode_flood,
    tounicode_range,
    untyped_leaf,
    xref_index,
)
from tests.pdf_fixtures import document, rasterised, table_pdf
from tests.pdf_heldout import held_out_pdf

from spectrafit.errors import SpectraFitError
from spectrafit.reading import (
    PdfExtraMissingError,
    PdfProcessError,
    PdfTableOptions,
    PdfTooLargeError,
    ReadError,
    read_pdf_tables,
)
from spectrafit.reading import _child as child
from spectrafit.reading import _pdf_guard as guard
from spectrafit.reading import _pdf_render as render_child
from spectrafit.reading import _pdf_text as text_child
from spectrafit.reading import pdf_tables as module
from spectrafit.reading._pdf_refusal import GuardRefusal, Refusal, RefusalKind, refusal_error

_WATCHED: Final = sys.platform in {"linux", "darwin"}
"""Platforms where the caller reads a child's resident size."""

_POSIX: Final = sys.platform != "win32"

_LINUX: Final = sys.platform == "linux"

_SMALL: Final = PdfTableOptions(
    deadline_s=2,
    render_deadline_s=2,
    max_pixels=10**7,
    max_decoded_bytes=2**20,
    text_memory_bytes=64 * 2**20,
    render_memory_bytes=256 * 2**20,
)
"""Bounds of a hostile read that loops: 2 s, 64 MiB of text child memory above its start, 1 MiB
decoded; the deadline is the only end a loop has."""

_BOUNDED: Final = _SMALL.model_copy(update={"deadline_s": 60})
"""Bounds of a hostile read that ends at a cap or the memory limit: those of `_SMALL` with a 60 s
deadline. A loaded machine can take more than 2 s to start the child and refuse, so a 2 s
deadline could win; these reads end in 0.2 s to 1 s on a workstation with every core busy, so
60 s leaves the deadline no chance to fire first."""

_SLACK_S: Final = 3.0
"""Seconds a refusal may take beyond the deadline and the kill grace (child start and poll)."""

_HUGE: Final = b"1" + b"0" * 400 + b".0"
"""A PDF number that overflows a double."""

_ENGINE: Final = module.OcrEngine(name="none", version="0", language="eng", data_sha256=None)

type Probe = tuple[Callable[[], bytes], PdfTableOptions, type[SpectraFitError], str | None, str]
"""A builder, the options, the refusal class, its cause (`PdfProcessError` only) and its text."""


def _memory(build: Callable[[], bytes], options: PdfTableOptions) -> Probe:
    """Return a probe that ends at the text child's memory limit.

    Args:
        build (Callable[[], bytes]): The builder.
        options (PdfTableOptions): The options.

    Returns:
        Probe: The probe.
    """
    return (build, options, PdfProcessError, "memory", "PDF text child passed")


_LOOP: Final = "deadline of 2 s"

PROBES: Final[dict[str, Probe]] = {
    "ref_loop": (ref_loop, _SMALL, PdfProcessError, "deadline", _LOOP),
    "ref_ring": (lambda: ref_ring(3), _SMALL, PdfProcessError, "deadline", _LOOP),
    "page_loop": (page_loop, _SMALL, PdfProcessError, "deadline", _LOOP),
    "predictor": (predictor_columns, _BOUNDED, PdfTooLargeError, None, "rows of 1500000000"),
    "ccitt": (ccitt_columns, _BOUNDED, PdfTooLargeError, None, "rows of 50000000 bytes"),
    "ccitt-memory": _memory(ccitt_columns, _BOUNDED.model_copy(update={"max_pixels": 10**8})),
    "cid_widths": _memory(lambda: cid_widths(2_000_000), _BOUNDED),
    "tounicode_range": _memory(lambda: tounicode_range(2_000_000), _BOUNDED),
    "xref_index": (lambda: xref_index(30_000_000), _SMALL, PdfProcessError, "deadline", _LOOP),
    "inline_nospace": (
        lambda: inline_nospace(2),
        _BOUNDED.model_copy(update={"max_decoded_bytes": 16 * 2**20}),
        PdfTooLargeError,
        None,
        "inline image holds more than 1048576",
    ),
    "tounicode_flood": (
        lambda: tounicode_flood(32),
        _SMALL.model_copy(update={"max_decoded_bytes": 2**26, "text_memory_bytes": 2**31}),
        PdfProcessError,
        "deadline",
        _LOOP,
    ),
    "untyped_leaf": (untyped_leaf, _BOUNDED, ReadError, None, "1 leaves but 1 pages, or not"),
}
"""Every probe with the one refusal it must end in: endless references at the kill after the
deadline, too wide rows at the pixel cap (and below it at the memory limit), font ranges at the
memory limit, the huge cross-reference index at the deadline (the guard's own check, or the kill on
a slow start; the guard's check alone is tested in process), the inline image at the inline cap, the
flood of character maps at the kill after the deadline, the untyped leaf at the page-tree check. The
probes that end at a deadline run under `_SMALL`, the others under `_BOUNDED`, so on any runner the
cap or the memory limit is reached first."""


@pytest.fixture(autouse=True)
def _no_ocr_engine() -> Iterator[None]:
    """Replace tesseract by an empty reading, so no test needs it.

    Yields:
        None: While the test runs.
    """
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(module, "_ocr_engine", lambda *_: ("none", _ENGINE))
        patch.setattr(module, "_run", lambda *_: b"")
        yield


@pytest.fixture
def spawned(monkeypatch: pytest.MonkeyPatch) -> list["subprocess.Popen[bytes]"]:
    """Record every child the text and render children start.

    Args:
        monkeypatch (pytest.MonkeyPatch): The fixture.

    Returns:
        list['subprocess.Popen[bytes]']: The children, in start order.
    """
    started: list[subprocess.Popen[bytes]] = []
    real = child.spawn

    def record(argv: tuple[str, ...]) -> "subprocess.Popen[bytes]":
        process = real(argv)
        started.append(process)
        return process

    monkeypatch.setattr(text_child, "spawn", record)
    monkeypatch.setattr(render_child, "spawn", record)
    return started


@pytest.mark.parametrize("name", list(PROBES))
def test_a_hostile_pdf_ends_in_one_typed_refusal_and_every_child_is_reaped(
    name: str, spawned: list["subprocess.Popen[bytes]"]
) -> None:
    """Each probe ends in its refusal, in time, in this process, with its children reaped."""
    build, options, kind, cause, text = PROBES[name]
    if cause == "memory" and not _WATCHED:
        pytest.skip("no resident-size watchdog on this platform")
    pdf = build()
    start = time.monotonic()
    with pytest.raises(kind, match=text) as refused:
        read_pdf_tables(pdf, options)
    elapsed = time.monotonic() - start
    assert elapsed < options.deadline_s + text_child.GRACE_S + _SLACK_S
    if cause is not None:
        assert isinstance(refused.value, PdfProcessError)
        assert refused.value.cause == cause, str(refused.value)
    assert spawned
    assert all(process.returncode is not None for process in spawned)


@pytest.mark.skipif(not _POSIX, reason="RLIMIT_CPU is POSIX only")
def test_the_text_child_is_ended_by_its_cpu_limit(
    monkeypatch: pytest.MonkeyPatch, spawned: list["subprocess.Popen[bytes]"]
) -> None:
    """A child given one CPU second ends by SIGXCPU long before its 20 s deadline."""
    monkeypatch.setattr(text_child, "cpu_budget", lambda _: 1)
    start = time.monotonic()
    with pytest.raises(PdfProcessError, match="CPU limit of 1 s") as stopped:
        read_pdf_tables(ref_loop(), PdfTableOptions(deadline_s=20))
    assert stopped.value.cause == "cpu"
    assert time.monotonic() - start < 10
    assert all(process.returncode is not None for process in spawned)


def test_the_cpu_budget_is_the_wall_clock_seconds_plus_one() -> None:
    """The kernel's limit lies a second past the caller's deadline, never below one second."""
    assert child.cpu_budget(2.0) == 3
    assert child.cpu_budget(2.1) == 4
    assert child.cpu_budget(-5.0) == 1


def test_a_read_past_its_deadline_starts_no_child(monkeypatch: pytest.MonkeyPatch) -> None:
    """A deadline passed before a child starts is cause ``deadline`` and no child runs."""

    def refuse(argv: tuple[str, ...]) -> "subprocess.Popen[bytes]":
        pytest.fail(f"a child was started: {argv[-1]}")

    monkeypatch.setattr(text_child, "spawn", refuse)
    monkeypatch.setattr(render_child, "spawn", refuse)
    late, options, pdf = time.monotonic() - 1, PdfTableOptions(), table_pdf("ruled")
    with pytest.raises(PdfProcessError, match="before the text layer") as text:
        text_child.read_text_layer(pdf, options, late)
    assert text.value.cause == "deadline"
    with pytest.raises(PdfProcessError, match="before page 1") as render:
        render_child.render_page(pdf, 0, options, late)
    assert render.value.cause == "deadline"


def test_the_guard_refuses_at_its_own_deadline() -> None:
    """The guard checks the deadline itself: a deadline passed is a refusal, never a read."""
    with pytest.raises(GuardRefusal) as late:
        guard.read_text(table_pdf("ruled"), PdfTableOptions(), time.monotonic() - 1)
    assert late.value.refusal.kind == "deadline"
    error = refusal_error(late.value.refusal, PdfTableOptions(deadline_s=7))
    assert isinstance(error, PdfProcessError)
    assert error.cause == "deadline"
    assert "reading the PDF passed its deadline of 7 s" in str(error)


def _chained(monkeypatch: pytest.MonkeyPatch, length: int | None) -> tuple[PDFObjRef, list[int]]:
    """Return a reference that starts a chain of ``length`` references, or a cycle for None.

    Object ``k`` of the chain is a reference to object ``k + 1``; object ``length + 1`` is the
    integer 7. In a cycle object 1 refers to itself. Every lookup is counted, and a lookup past
    four times the guard's hop limit fails the test, so a lost limit fails at once, never hangs.

    Args:
        monkeypatch (pytest.MonkeyPatch): Replaces the document's object lookup.
        length (int | None): References in a row; None for a reference to itself.

    Returns:
        tuple[PDFObjRef, list[int]]: The first reference and the list of looked-up objects.
    """
    document = PDFDocument(PDFParser(io.BytesIO(table_pdf("ruled"))))
    looked: list[int] = []

    def getobj(objid: int) -> PDFObjRef | int:
        looked.append(objid)
        if len(looked) > 4 * guard._HOPS:  # noqa: SLF001  # the limit under test
            pytest.fail(f"the guard followed {len(looked)} references")
        if length is None:
            return PDFObjRef(document, 1)
        return PDFObjRef(document, objid + 1) if objid < length else 7

    monkeypatch.setattr(document, "getobj", getobj)
    return PDFObjRef(document, 1), looked


def test_the_guard_follows_references_up_to_its_hop_limit_and_refuses_more(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A chain one short of the limit resolves; at the limit and in a cycle it is refused.

    The guard tests at most `_HOPS` objects of a chain, so ``_HOPS - 1`` references reach the
    value and ``_HOPS`` are a refusal ``nesting`` after exactly ``_HOPS`` lookups.
    """
    hops = guard._HOPS  # noqa: SLF001  # the limit under test
    assert hops == 32
    first, looked = _chained(monkeypatch, hops - 1)
    assert guard._resolve(first) == 7  # noqa: SLF001  # the helper under test
    assert len(looked) == hops - 1
    for length in (hops, None):
        first, looked = _chained(monkeypatch, length)
        with pytest.raises(GuardRefusal) as refused:
            guard._resolve(first)  # noqa: SLF001  # the helper under test
        assert refused.value.refusal.kind == "nesting"
        assert len(looked) == hops


def test_the_text_child_is_killed_at_the_deadline_when_pdfminer_spins() -> None:
    """A loop no hook reaches ends at the kill, cause ``deadline``, not at the CPU limit."""
    options = PdfTableOptions(deadline_s=1)
    start = time.monotonic()
    with pytest.raises(PdfProcessError, match="text child passed the read's deadline") as late:
        read_pdf_tables(ref_loop(), options)
    assert late.value.cause == "deadline"
    assert time.monotonic() - start < options.deadline_s + text_child.GRACE_S + _SLACK_S


_PLATFORM_KEYS: Final = frozenset({"LC_CTYPE", "__CF_USER_TEXT_ENCODING"})
"""Variables the interpreter (PEP 538 locale coercion) or macOS adds to an empty environment."""


def test_a_child_gets_the_allowlisted_environment_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """A variable of the caller outside `CHILD_ENV_KEYS` never reaches a child."""
    monkeypatch.setenv("SPECTRAFIT_PROBE_SECRET", "x")
    env = child.child_env()
    assert "SPECTRAFIT_PROBE_SECRET" not in env
    assert set(env) <= set(child.CHILD_ENV_KEYS)
    script = "import os, sys; sys.stdout.write(','.join(sorted(os.environ)))"
    probe = child.spawn((sys.executable, "-I", "-c", script))
    out, _ = probe.communicate(timeout=60)
    seen = set(out.decode().split(",")) - {""}
    assert "SPECTRAFIT_PROBE_SECRET" not in seen
    assert seen <= set(child.CHILD_ENV_KEYS) | _PLATFORM_KEYS


@pytest.mark.skipif(not _POSIX, reason="exit statuses of signals are POSIX only")
@pytest.mark.parametrize(
    ("code", "cause"),
    [
        ("os._exit(3)", "memory"),
        ("os._exit(4)", "start"),
        ("os._exit(7)", "crash"),
        ("os.kill(os.getpid(), signal.SIGXCPU)", "cpu"),
    ],
    ids=["memory", "orphan", "crash", "cpu"],
)
def test_the_exit_status_of_a_child_names_its_cause(code: str, cause: str) -> None:
    """`EXIT_MEMORY`, `EXIT_ORPHAN`, another status and SIGXCPU each give their cause."""
    process = child.spawn((sys.executable, "-I", "-c", f"import os, signal; {code}"))
    watch = child.Watch(
        what="test child", start_s=1, deadline=0, deadline_text="-", memory=1, cpu=1
    )
    with pytest.raises(child.ChildStopError) as stopped:
        child.ended(process, watch)
    assert stopped.value.cause == cause
    assert process.returncode is not None


def test_the_resident_size_of_a_live_and_a_reaped_process() -> None:
    """The watchdog reads a live process's size; a reaped one has none."""
    if _WATCHED:
        size = child.rss_bytes(os.getpid())
        assert size is not None
        assert size > 2**20
    process = child.spawn((sys.executable, "-I", "-c", "pass"))
    process.communicate(timeout=60)
    assert child.rss_bytes(process.pid) is None


def _state(pid: int) -> str | None:
    """Read the state letter of a process from ``/proc``.

    The process can be reaped between any two reads; then its entry is gone (``ENOENT``) or a
    read of the open entry fails with ``ESRCH``.

    Returns:
        str | None: The state letter (``Z`` for a zombie), None once the process is gone.
    """
    try:
        return Path(f"/proc/{pid}/stat").read_text().split()[2]
    except (FileNotFoundError, ProcessLookupError):
        return None


@pytest.mark.skipif(not _LINUX, reason="the parent-death signal is Linux only: not run here")
def test_a_child_dies_with_its_parent() -> None:
    """A child that set the parent-death signal ends when its parent is killed.

    The parent is a middle process that starts the child, prints the child's pid and sleeps;
    after SIGKILL to the middle process the child must be gone or a zombie within 5 s.
    """
    grandchild = (
        "import os, sys, time\n"
        "from spectrafit.reading._child import die_with_parent\n"
        "die_with_parent(os.getppid())\n"
        "sys.stdout.write('ready\\n')\n"
        "sys.stdout.flush()\n"
        "time.sleep(60)\n"
    )
    middle = (
        "import subprocess, sys, time\n"
        f"child = subprocess.Popen([sys.executable, '-I', '-c', {grandchild!r}],"
        " stdout=subprocess.PIPE)\n"
        "child.stdout.readline()\n"
        "sys.stdout.write(f'{child.pid}\\n')\n"
        "sys.stdout.flush()\n"
        "time.sleep(60)\n"
    )
    parent = subprocess.Popen(  # noqa: S603  # this interpreter, a fixed script
        [sys.executable, "-c", middle], stdout=subprocess.PIPE
    )
    assert parent.stdout is not None
    pid = int(parent.stdout.readline())
    try:
        parent.kill()
        parent.wait(timeout=10)
        end = time.monotonic() + 5
        while time.monotonic() < end and _state(pid) not in {None, "Z"}:
            time.sleep(0.05)
        assert _state(pid) in {None, "Z"}
    finally:
        with suppress(OSError):
            os.kill(pid, signal.SIGKILL)
        parent.stdout.close()


@pytest.mark.skipif(not _LINUX, reason="the parent-death signal is Linux only: not run here")
def test_a_child_whose_parent_is_already_gone_exits_as_an_orphan() -> None:
    """A parent pid that is not the real parent means the caller died first: `EXIT_ORPHAN`."""
    script = (
        f"from spectrafit.reading._child import die_with_parent; die_with_parent({os.getpid() + 1})"
    )
    run = subprocess.run(  # noqa: S603  # this interpreter, a fixed script
        [sys.executable, "-I", "-c", script], check=False, timeout=60
    )
    assert run.returncode == child.EXIT_ORPHAN


_PARITY: Final = {
    "ruled": lambda: table_pdf("ruled"),
    "unruled": lambda: table_pdf("unruled"),
    "held-out": held_out_pdf,
    "rasterised": lambda: rasterised(table_pdf("ruled")),
    "overflow": lambda: table_pdf("ruled", b"BT /F1 5 Tf 1 0 0 1 %s 10 Tm (x) Tj ET\n" % _HUGE),
    "white-ink": lambda: table_pdf("ruled", b"/Separation cs 0 sc\n", b""),
    "caption": lambda: document(b"BT /F1 10 Tf 60 30 Td (Figure 1. Spectra.) Tj ET"),
    "glyph-grid": lambda: glyphs_grid(120, 4),
}
"""Documents whose text layer the child must read exactly as the guard reads it in process: the
three tables, a page without a text layer, a glyph at an infinite position, a Separation colour,
a page of text without a table, and a grid of one glyph per cell."""


@pytest.mark.parametrize("name", list(_PARITY))
def test_the_child_reads_the_text_layer_the_guard_reads_in_process(name: str) -> None:
    """The child sends the page tables built in process from the guard's layer.

    Infinities cross as such; each page frame holds the table `_text_table` builds from the
    guard's glyphs and images, and whether the page has text.
    """
    pdf, options = _PARITY[name](), PdfTableOptions()
    layer = guard.read_text(pdf, options, time.monotonic() + 60)
    here = text_child.read_tables(pdf, options, time.monotonic() + 60)
    there = text_child.read_text_layer(pdf, options, time.monotonic() + 60)
    assert there.model_dump_json() == here.model_dump_json()
    assert [p.has_text for p in here.pages] == [bool(p.pieces) for p in layer.pages]
    assert [p.index for p in here.pages] == [p.index for p in layer.pages]
    found, build = module._Images, module._text_table  # noqa: SLF001  # the helpers under test
    for text, page in zip(layer.pages, here.pages, strict=True):
        images = found(boxes=tuple(text.images), unknown=text.unknown_image)
        table, cells = build(text.pieces, text.index + 1, images, options.max_cells)
        assert (page.table, cells) == (table, 0)
        assert (page.width, page.height) == (text.width, text.height)
        assert (page.unknown_image, page.image_cover) == (text.unknown_image, text.image_cover)


_CLASSES: Final[dict[RefusalKind, type[SpectraFitError]]] = {
    "decoded_bytes": PdfTooLargeError,
    "content_bytes": PdfTooLargeError,
    "inline_bytes": PdfTooLargeError,
    "form_depth": PdfTooLargeError,
    "items": PdfTooLargeError,
    "cells": PdfTooLargeError,
    "document_cells": PdfTooLargeError,
    "image_pixels": PdfTooLargeError,
    "decode_params": PdfTooLargeError,
    "pages": PdfTooLargeError,
    "render_pixels": PdfTooLargeError,
    "page_box": ReadError,
    "chain_corrupt": ReadError,
    "nesting": ReadError,
    "unreadable": ReadError,
    "render_unreadable": ReadError,
    "deadline": PdfProcessError,
    "extra_missing": PdfExtraMissingError,
}


def test_every_refusal_kind_has_its_class_and_a_caller_text() -> None:
    """Each kind gives one class; the text comes from the caller's table and options."""
    assert set(_CLASSES) == set(get_args(RefusalKind.__value__))
    options = PdfTableOptions(max_items=1234)
    for kind, cls in _CLASSES.items():
        error = refusal_error(Refusal(kind=kind, value=5, page=2, detail="Boom"), options)
        assert type(error) is cls, kind
        assert error.next_step
    items = refusal_error(Refusal(kind="items"), options)
    assert "more than 1234 glyphs" in str(items)
    unreadable = refusal_error(Refusal(kind="render_unreadable", page=3), options)
    assert "page 3 (unknown)" in str(unreadable)
    cells = refusal_error(Refusal(kind="cells", value=90_000, page=4), options)
    assert str(cells).startswith("the table on page 4 has 90000 cells, above the cap")
    assert "max_cells (at most 1000000)" in cells.next_step


def test_the_document_cell_refusal_crosses_the_boundary_and_names_its_cap() -> None:
    """The kind ``document_cells`` round-trips as a reply frame; its text is the caller's.

    The child sends only the kind, the running total and the page; the cap in the message is
    the caller's own ``max_document_cells``.
    """
    refusal = Refusal(kind="document_cells", value=110_000, page=11)
    frame = text_child.TextReply(status="refused", refusal=refusal).model_dump_json()
    assert text_child.TextReply.model_validate_json(frame).refusal == refusal
    error = refusal_error(refusal, PdfTableOptions(max_document_cells=100_000))
    assert isinstance(error, PdfTooLargeError)
    expected = "the tables up to page 11 have 110000 cells, above the document cap of 100000"
    assert str(error).startswith(expected)
    assert "max_document_cells (at most 1000000)" in error.next_step


@pytest.mark.parametrize("detail", ["two words", "x" * 65, "1abc", "a.b", "émile"])
def test_a_refusal_carries_no_free_text(detail: str) -> None:
    """A child can name a class, never send a sentence: the detail is an identifier."""
    with pytest.raises(ValidationError):
        Refusal(kind="render_unreadable", detail=detail)
    with pytest.raises(ValidationError):
        render_child.RenderReply.model_validate_json(
            '{"status": "refused", "refusal": {"kind": "unreadable"}, "problem": "x"}'
        )


def test_the_child_answer_types_every_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """In the child a guard refusal, a recursion and any parser error become typed refusals."""
    request = text_child.TextRequest(options=PdfTableOptions(), seconds=60)
    frames = text_child.answer(request, table_pdf("ruled"))
    head = text_child.TextReply.model_validate_json(frames[0])
    assert (head.status, head.pages, head.leaves, head.leaves_match) == ("read", 1, 1, True)
    assert len(frames) == 2
    for failure, kind in (
        (GuardRefusal(Refusal(kind="page_box", page=1)), "page_box"),
        (RecursionError(), "nesting"),
        (KeyError("pdfminer"), "unreadable"),
    ):

        def fail(*_: object, failure: BaseException = failure) -> text_child.TextLayer:
            raise failure

        monkeypatch.setattr(guard, "read_text", fail)
        (reply,) = text_child.answer(request, b"%PDF-1.4")
        refusal = text_child.TextReply.model_validate_json(reply).refusal
        assert refusal is not None
        assert refusal.kind == kind

    def exhausted(*_: object) -> text_child.TextLayer:
        raise MemoryError

    monkeypatch.setattr(guard, "read_text", exhausted)
    with pytest.raises(MemoryError):
        text_child.answer(request, b"%PDF-1.4")


def test_a_page_frame_is_capped_by_the_item_and_cell_caps() -> None:
    """The cap of a page frame grows with ``max_items`` and ``max_cells``."""
    items, cells = text_child.ITEM_BYTES, text_child.CELL_BYTES
    assert text_child.page_cap(1000, 10) == 1000 * items + 10 * cells + 2**16
    assert text_child.page_cap(2000, 10) > text_child.page_cap(1000, 10)
    assert text_child.page_cap(1000, 20) > text_child.page_cap(1000, 10)


def test_a_table_at_the_caps_fits_its_page_frame_and_a_larger_frame_is_refused() -> None:
    """A page of as many glyphs and cells as the caps allow crosses; a frame over the cap not.

    One glyph per cell (`glyphs_grid`): 400 glyphs and 400 cells at caps of 400 each.
    """
    count = 400
    options = PdfTableOptions(max_items=count, max_cells=count)
    layer = text_child.read_text_layer(glyphs_grid(count, 40), options, time.monotonic() + 60)
    (page,) = layer.pages
    assert page.table is not None
    assert len(page.table.cells) == count
    cap = text_child.page_cap(count, count)
    assert len(page.model_dump_json().encode()) <= cap
    head = text_child.TextReply(status="read", pages=1)
    with pytest.raises(ValueError, match=f"over the cap of {cap}"):
        text_child._pages(io.BytesIO(child.FRAME.pack(cap + 1)), head, options)  # noqa: SLF001  # the frame reader


def _pdfminer_inline(content: bytes) -> list[int]:
    """Return the length of every inline image's data as pdfminer's content parser reads it.

    Args:
        content (bytes): A content stream.

    Returns:
        list[int]: The data lengths, in order.
    """
    parser = PDFContentParser([PDFStream({}, content)])
    lengths: list[int] = []
    while True:
        try:
            _, obj = parser.nextobject()
        except PSEOF:
            return lengths
        if isinstance(obj, PDFStream):
            lengths.append(len(obj.rawdata or b""))


_TOKENS: Final = [b"/W 1", b"/H 1", b"/BPC 8", b"/CS /G", b"/D [0 1]", b"/X (a ID b EI c)", b"/I 8"]
_PIECES: Final = [b"E", b"I", b"EI", b"EEI", b"EIEI", b" ", b"\n", b"~>", b"ID", b"BI", b"a", b"8"]


@settings(max_examples=300, deadline=None)
@given(
    tokens=st.lists(st.sampled_from(_TOKENS), max_size=4),
    after_bi=st.sampled_from([b" ", b"", b"\n"]),
    before_id=st.sampled_from([b" ", b"", b"\n"]),
    ascii85=st.booleans(),
    data=st.lists(st.sampled_from(_PIECES), max_size=120).map(b"".join),
)
def test_the_inline_check_never_measures_less_than_pdfminer_reads(
    *, tokens: list[bytes], after_bi: bytes, before_id: bytes, ascii85: bool, data: bytes
) -> None:
    """For every inline image pdfminer reads, the guard measures at least its length.

    ``8ID`` without white space, ``BI/W`` and data full of ``E``, ``EI`` and ``EEI`` included:
    a cap of one byte below what pdfminer collects is always refused.
    """
    first = [b"/F /A85"] if ascii85 else []
    content = b"q BI" + after_bi + b" ".join(first + tokens) + before_id + b"ID " + data
    content += b"\nEI Q ~> Q"
    lengths = _pdfminer_inline(content)
    if not lengths or max(lengths) == 0:
        return
    with pytest.raises(GuardRefusal):
        guard._check_inline(content, max(lengths) - 1)  # noqa: SLF001  # the helper under test


def test_an_id_after_a_number_starts_inline_data() -> None:
    """``/BPC 8ID`` is the number 8 and the keyword ID to pdfminer; ``/8ID`` is one name."""
    data = b"a" * 64
    with pytest.raises(GuardRefusal):
        guard._check_inline(b"BI /BPC 8ID " + data + b" EI", 32)  # noqa: SLF001  # the helper under test
    guard._check_inline(b"BI /BPC /8ID " + data + b" EI", 32)  # noqa: SLF001  # the helper under test
