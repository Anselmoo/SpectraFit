"""Held-out table style for the PDF table reader.

The layout was chosen independently of the extractor and owes nothing to its code. Its expected
cells are the truth: when the extractor disagrees, the extractor is fixed or the failure is
reported; these expectations are never edited to match it.

The style differs from the other fixtures on purpose: matplotlib's PDF backend as producer
(Type 3 DejaVu fonts, not a standard font), centred columns, booktabs rules (three horizontal
rules, no vertical ones), a Unicode minus sign (U+2212), sigma in parentheses with and without
a decimal point (``57.4(1.9)``), units inline after the number, footnote marks as mathtext
superscripts (smaller, raised glyphs) and a caption above and a note below the table.
"""

import io
from typing import Final

import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from pydantic import BaseModel, ConfigDict

mpl.use("Agg")


class HeldOutCell(BaseModel):
    """The expected reading of one cell.

    Attributes:
        text (str): The visible text of the cell without its footnote marks.
        value (float | None): The number, None for a text cell.
        sigma (float | None): The standard uncertainty, None where the cell gives none.
        unit (str): The unit written in the cell after the number, empty if none.
        footnotes (tuple[str, ...]): The footnote marks of the cell, in reading order.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str
    value: float | None = None
    sigma: float | None = None
    unit: str = ""
    footnotes: tuple[str, ...] = ()


_MINUS: Final = "−"

HELD_OUT_SOURCE: Final = "synthetic, matplotlib PDF backend (tests/pdf_heldout.py); CC0 test data"
"""Where the held-out document comes from and under which licence."""

HELD_OUT_CELLS: Final[tuple[tuple[HeldOutCell, ...], ...]] = (
    (
        HeldOutCell(text="Peak"),
        HeldOutCell(text="E (eV)"),
        HeldOutCell(text="Shift (eV)"),
        HeldOutCell(text="FWHM (eV)"),
        HeldOutCell(text="Area"),
    ),
    (
        HeldOutCell(text="A"),
        HeldOutCell(text="7112.35(4)", value=7112.35, sigma=0.04),
        HeldOutCell(text=f"{_MINUS}0.52(3)", value=-0.52, sigma=0.03),
        HeldOutCell(text="1.20 ± 0.05", value=1.20, sigma=0.05, footnotes=("a",)),
        HeldOutCell(text="12.5(8) %", value=12.5, sigma=0.8, unit="%"),
    ),
    (
        HeldOutCell(text="B"),
        HeldOutCell(text="7113.9(1)", value=7113.9, sigma=0.1),
        HeldOutCell(text="1.03(12)", value=1.03, sigma=0.12),
        HeldOutCell(text="1.20", value=1.20, footnotes=("a",)),
        HeldOutCell(text="30.1 ± 1.5 %", value=30.1, sigma=1.5, unit="%"),
    ),
    (
        HeldOutCell(text="C", footnotes=("b",)),
        HeldOutCell(text="7114.62(7)", value=7114.62, sigma=0.07),
        HeldOutCell(text="2.25(6)", value=2.25, sigma=0.06),
        HeldOutCell(text="2.4(2)", value=2.4, sigma=0.2),
        HeldOutCell(text="57.4(1.9) %", value=57.4, sigma=1.9, unit="%"),
    ),
)
"""The table as rows of cells, header first."""

_CAPTION: Final = "Table 3. Pre-edge components of the Fe K-edge fit (synthetic)."
_NOTE: Final = "a: held equal in the fit.  b: assignment tentative."
_COLUMN_X: Final = (0.12, 0.30, 0.48, 0.66, 0.85)
_FIRST_ROW_Y: Final = 0.70
_ROW_STEP: Final = 0.07
_FONT_SIZE: Final = 10


def _label(cell: HeldOutCell) -> str:
    r"""Return the matplotlib string of a cell: its text plus its marks as mathtext superscripts.

    Args:
        cell (HeldOutCell): The cell.

    Returns:
        str: The text, with ``$^{\mathrm{a}}$`` appended per mark.
    """
    return cell.text + "".join(rf"$^{{\mathrm{{{mark}}}}}$" for mark in cell.footnotes)


def held_out_pdf() -> bytes:
    """Draw the held-out table on one page and return the PDF bytes.

    Returns:
        bytes: A one-page PDF with the caption, the booktabs table of `HELD_OUT_CELLS` and the
            note.
    """
    figure = Figure(figsize=(7.5, 4.0))
    figure.text(0.05, 0.88, _CAPTION, fontsize=_FONT_SIZE)
    for row, cells in enumerate(HELD_OUT_CELLS):
        y = _FIRST_ROW_Y - row * _ROW_STEP
        for x, cell in zip(_COLUMN_X, cells, strict=True):
            figure.text(x, y, _label(cell), fontsize=_FONT_SIZE, ha="center", va="baseline")
    bottom = _FIRST_ROW_Y - (len(HELD_OUT_CELLS) - 1) * _ROW_STEP - 0.04
    for y, width in ((0.79, 1.2), (_FIRST_ROW_Y - 0.03, 0.6), (bottom, 1.2)):
        figure.add_artist(Line2D([0.04, 0.95], [y, y], linewidth=width, color="black"))
    figure.text(0.05, bottom - 0.08, _NOTE, fontsize=_FONT_SIZE - 2)
    buffer = io.BytesIO()
    figure.savefig(buffer, format="pdf", metadata={"CreationDate": None})
    return buffer.getvalue()
