"""Palette (indexed-colour) image marks only in the HTML report, never in a PDF export.

matplotlib writes an RGB image of 256 colours or fewer as an indexed image when PDF compression
is on, and a colour-mapped raster drawn from a 256-entry table always has at most 256 colours.
The PDF export therefore turns compression off, and every image XObject in the file is counted
here by its colour space with a PDF parser (pdfminer.six).

There is no arXiv profile to test; the target is a parameter of the golden map, so a further profile
can join this test.
"""

import io

import numpy as np
import pytest
from pdfminer.pdfdocument import PDFDocument
from pdfminer.pdfparser import PDFParser
from pdfminer.pdftypes import PDFStream, resolve1
from pdfminer.psparser import PSLiteral

from spectrafit.show.build import build
from spectrafit.show.draft import (
    NEUTRAL,
    AxisDraft,
    Explicit,
    FigureDraft,
    PanelDraft,
    RasterDraft,
    Target,
)
from spectrafit.show.mpl import render
from spectrafit.show.spec import FigureSpec

_MAX_PDF_BYTES = 50 * 1024 * 1024
"""The largest file cap of a journal target; arXiv states none."""


def _golden_map(target: Target) -> FigureSpec:
    """Build the golden 2-D map: a smooth peak on a 64 by 48 grid with a colour bar.

    Args:
        target (Target): Size, type and palette.

    Returns:
        FigureSpec: One panel with one `Raster`.
    """
    x = np.linspace(0.0, 1.0, 64)
    y = np.linspace(0.0, 1.0, 48)
    grid = tuple(
        tuple(float(np.exp(-8.0 * ((a - 0.5) ** 2 + (b - 0.5) ** 2))) for a in x) for b in y
    )
    panel = PanelDraft(
        x=AxisDraft(label="energy transfer", unit="eV"),
        y=AxisDraft(label="incident energy", unit="eV"),
        layers=(
            RasterDraft(
                values=grid,
                x0=0.0,
                x1=1.0,
                y0=0.0,
                y1=1.0,
                limits=Explicit(vmin=0.0, vmax=1.0),
                label="intensity",
            ),
        ),
    )
    return build(FigureDraft(panels=(panel,), description="golden 2-D map"), target)


def _colour_space(stream: PDFStream) -> str:
    """Name the colour space of an image XObject.

    Args:
        stream (PDFStream): The image.

    Returns:
        str: ``Indexed``, ``DeviceRGB``, ``DeviceGray`` or the family name of an array space.
    """
    space = resolve1(stream.attrs.get("ColorSpace"))
    head = resolve1(space[0]) if isinstance(space, list) else space
    assert isinstance(head, PSLiteral)
    return str(head.name)


def _image_spaces(pdf: bytes) -> list[str]:
    """List the colour space of every image XObject in a PDF.

    Args:
        pdf (bytes): The file.

    Returns:
        list[str]: One colour-space name per image object, in object order.
    """
    document = PDFDocument(PDFParser(io.BytesIO(pdf)))
    spaces: list[str] = []
    for xref in document.xrefs:
        for object_id in xref.get_objids():
            obj = document.getobj(object_id)
            if not isinstance(obj, PDFStream):
                continue
            subtype = resolve1(obj.attrs.get("Subtype"))
            if isinstance(subtype, PSLiteral) and subtype.name == "Image":
                spaces.append(_colour_space(obj))
    return spaces


@pytest.mark.parametrize("target", [NEUTRAL], ids=["neutral"])
def test_a_2d_map_exported_to_pdf_has_no_indexed_colour_image(target: Target) -> None:
    spaces = _image_spaces(render(_golden_map(target), "pdf"))
    assert spaces, "the map and its colour bar must be in the PDF as images"
    assert "Indexed" not in spaces
    assert set(spaces) == {"DeviceRGB"}


def test_the_uncompressed_pdf_of_the_golden_map_stays_under_the_journal_file_cap() -> None:
    assert len(render(_golden_map(NEUTRAL), "pdf")) <= _MAX_PDF_BYTES


def test_turning_compression_off_leaves_the_pdf_deterministic() -> None:
    spec = _golden_map(NEUTRAL)
    assert render(spec, "pdf") == render(spec, "pdf")
