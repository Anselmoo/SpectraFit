"""Typed refusals of the PDF reader's child processes and their caller-side texts.

The text child (`spectrafit.reading._pdf_text`) and the render child
(`spectrafit.reading._pdf_render`) read untrusted bytes, so no text they produce reaches a message:
a refusal crosses the process boundary as a `Refusal`, a kind from a closed list and at most two
integers and one identifier, and the caller builds the message from its own table, `refusal_error`,
with the limits of its own `PdfTableOptions`. The guard (`spectrafit.reading._pdf_guard`) raises
`GuardRefusal` with the same `Refusal` wherever it stops, so a refusal in the child and the same
refusal read in process give the same class and the same text.
"""

from typing import Final, Literal, NoReturn

from pydantic import BaseModel, ConfigDict, Field

from spectrafit.errors import SpectraFitError
from spectrafit.reading._files import ReadError
from spectrafit.reading.pdf_tables import (
    MAX_CONTENT_BYTES_CEILING,
    MAX_DECODED_BYTES_CEILING,
    MAX_INLINE_CEILING,
    MAX_OCR_PIXELS_CEILING,
    MAX_PDF_DOCUMENT_CELLS_CEILING,
    MAX_PDF_ITEMS_CEILING,
    MAX_PDF_PAGES_CEILING,
    PdfExtraMissingError,
    PdfProcessError,
    PdfTableOptions,
    PdfTooLargeError,
    ProcessCause,
    _cells_problem,
    _cells_step,
    _raise_step,
)

MAX_FORM_DEPTH: Final = 12
"""Deepest accepted nesting of form XObjects; a parameter table needs one or two levels."""

type RefusalKind = Literal[
    "decoded_bytes",
    "content_bytes",
    "inline_bytes",
    "form_depth",
    "items",
    "cells",
    "document_cells",
    "image_pixels",
    "decode_params",
    "pages",
    "page_box",
    "chain_corrupt",
    "nesting",
    "unreadable",
    "deadline",
    "render_unreadable",
    "render_pixels",
    "extra_missing",
]
"""Why a child or the guard refused; each kind has one fixed message in `refusal_error`."""

_COMPLETE: Final = "check that the file is a complete PDF"


class Refusal(BaseModel):
    """A refusal as it crosses the process boundary: a kind and its numbers, no free text.

    Attributes:
        kind (RefusalKind): Why.
        value (int): The number the message names besides the limits of the options: the pixels
            of an image or a rendered page, the bytes of a decoded row, the cells of a table, or
            the cells of the document's tables up to the page named; 0 if the kind
            names none.
        page (int): The 1-based page the message names; 0 if none.
        detail (str): The class name of a renderer failure, an identifier of at most 64
            characters; empty for every other kind.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: RefusalKind
    value: int = Field(default=0, ge=0, le=2**64)
    page: int = Field(default=0, ge=0, le=MAX_PDF_PAGES_CEILING + 1)
    detail: str = Field(default="", pattern=r"^[A-Za-z_][A-Za-z0-9_]{0,63}$|^$")


class GuardRefusal(SpectraFitError):  # noqa: N818  # a carrier the reader converts, never a user's
    """The guard stops a read: it carries the `Refusal`, the reader turns it into its error.

    Its own text names only the kind; `refusal_error` gives the text a user sees.

    Attributes:
        refusal (Refusal): Why the guard stopped.
    """

    def __init__(self, refusal: Refusal) -> None:
        """Store the refusal; it is the only argument, so pickling round-trips.

        Args:
            refusal (Refusal): Why the guard stopped.
        """
        super().__init__(
            f"the PDF guard refused the read ({refusal.kind})", "turn it into its error"
        )
        self.args = (refusal,)
        self.refusal = refusal


def _too_large(problem: str, option: str, ceiling: int) -> PdfTooLargeError:
    """Return a cap refusal whose next step names the option and its ceiling.

    Args:
        problem (str): What exceeded the cap.
        option (str): The `PdfTableOptions` field.
        ceiling (int): Its largest value.

    Returns:
        PdfTooLargeError: The error.
    """
    return PdfTooLargeError(problem, _raise_step(option, ceiling))


def _cap_error(refusal: Refusal, options: PdfTableOptions) -> PdfTooLargeError | None:
    """Return the error of a cap refusal, or None for a kind that is no cap.

    Args:
        refusal (Refusal): The refusal.
        options (PdfTableOptions): The caller's limits, which the message names.

    Returns:
        PdfTooLargeError | None: The error.
    """
    o, kind = options, refusal.kind
    texts: dict[str, tuple[str, str, int]] = {
        "decoded_bytes": (
            f"the decoded streams exceed {o.max_decoded_bytes} bytes",
            "max_decoded_bytes",
            MAX_DECODED_BYTES_CEILING,
        ),
        "content_bytes": (
            f"the content streams run exceed {o.max_content_bytes} bytes",
            "max_content_bytes",
            MAX_CONTENT_BYTES_CEILING,
        ),
        "inline_bytes": (
            f"an inline image holds more than {o.max_inline_bytes} bytes",
            "max_inline_bytes",
            MAX_INLINE_CEILING,
        ),
        "items": (
            f"a page draws more than {o.max_items} glyphs, paths and images",
            "max_items",
            MAX_PDF_ITEMS_CEILING,
        ),
        "image_pixels": (
            f"an image has {refusal.value} pixels, above the cap",
            "max_pixels",
            MAX_OCR_PIXELS_CEILING,
        ),
        "decode_params": (
            f"a stream's decode parameters ask for rows of {refusal.value} bytes, above the cap",
            "max_pixels",
            MAX_OCR_PIXELS_CEILING,
        ),
        "document_cells": (
            (
                f"the tables up to page {refusal.page} have {refusal.value} cells, above the "
                f"document cap of {o.max_document_cells}"
            ),
            "max_document_cells",
            MAX_PDF_DOCUMENT_CELLS_CEILING,
        ),
        "pages": (
            f"the file has more than {o.max_pages} pages, above the cap",
            "max_pages",
            MAX_PDF_PAGES_CEILING,
        ),
        "render_pixels": (
            f"page {refusal.page} renders to {refusal.value} pixels, above the cap",
            "max_pixels",
            MAX_OCR_PIXELS_CEILING,
        ),
    }
    if kind == "cells":
        return PdfTooLargeError(_cells_problem(refusal.page, refusal.value), _cells_step())
    if kind not in texts:
        return None
    problem, option, ceiling = texts[kind]
    return _too_large(problem, option, ceiling)


def refusal_error(refusal: Refusal, options: PdfTableOptions) -> SpectraFitError:
    """Return the typed error of a refusal, its text built here from the caller's options.

    Caps are `PdfTooLargeError`, unreadable bytes `ReadError`, the deadline `PdfProcessError`
    with cause ``deadline`` and a missing extra `PdfExtraMissingError`; no text of the child or
    of a third-party library is part of the message.

    Args:
        refusal (Refusal): The refusal.
        options (PdfTableOptions): The caller's limits.

    Returns:
        SpectraFitError: The error to raise.
    """
    capped = _cap_error(refusal, options)
    if capped is not None:
        return capped
    read_errors = {
        "page_box": (f"page {refusal.page} has no finite, positive page box", _COMPLETE),
        "chain_corrupt": ("a compressed stream inside a filter chain is corrupt", "repair the PDF"),
        "nesting": (
            "the PDF nests its objects deeper than the reader can follow",
            "repair the PDF",
        ),
        "unreadable": ("the bytes are not a readable PDF", _COMPLETE),
        "render_unreadable": (
            f"the renderer cannot read page {refusal.page} ({refusal.detail or 'unknown'})",
            _COMPLETE,
        ),
    }
    if refusal.kind in read_errors:
        return ReadError(*read_errors[refusal.kind])
    if refusal.kind == "form_depth":
        problem = f"form XObjects are nested deeper than {MAX_FORM_DEPTH}"
        return PdfTooLargeError(problem, "the page is no plain table; extract it by hand")
    if refusal.kind == "extra_missing":
        problem = "reading PDF tables needs the optional pdf extra (pdfplumber, pdfminer.six)"
        return PdfExtraMissingError(problem, "pip install 'spectrafit[pdf]'")
    cause: ProcessCause = "deadline"
    problem = f"reading the PDF passed its deadline of {options.deadline_s:g} s"
    return PdfProcessError(cause, problem, "raise PdfTableOptions.deadline_s")


def raise_refusal(refusal: Refusal, options: PdfTableOptions) -> NoReturn:
    """Raise the typed error of a refusal, a `SpectraFitError` (see `refusal_error`).

    Args:
        refusal (Refusal): The refusal.
        options (PdfTableOptions): The caller's limits.
    """
    error = refusal_error(refusal, options)
    raise error
