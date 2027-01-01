"""The PNG preview of a prepared signal, for tools that return one.

A preview or a figure goes out as image content, never as numbers in the JSON. The picture is the
signal figure of the show unit at the neutral target; when its PNG would not fit the image budget
it is drawn again at a lower resolution, and left out when even the lowest does not fit.
"""

import base64
from collections.abc import Callable
from typing import Final

from pydantic import JsonValue, ValidationError

from spectrafit.errors import SpectraFitError
from spectrafit.mcp._bounds import MAX_IMAGE_BYTES
from spectrafit.project.tiers import PreparedSignal
from spectrafit.show.builders import signal_figure
from spectrafit.show.draft import NEUTRAL
from spectrafit.show.mpl import render

RESOLUTIONS: Final = (NEUTRAL.dpi, 150, 72)
"""The dots per inch to try, the target's own first; 72 is the lowest a target allows."""

type Draw = Callable[[PreparedSignal, int], bytes]
"""Draw a signal as PNG at a resolution."""


def draw_png(signal: PreparedSignal, dpi: int) -> bytes:
    """Draw a signal against its axis as PNG.

    Args:
        signal (PreparedSignal): The signal; a million points are decimated by the figure.
        dpi (int): Dots per inch, at least 72.

    Returns:
        bytes: The PNG file.
    """
    figure = signal_figure(signal, target=NEUTRAL.model_copy(update={"dpi": dpi}))
    return render(figure, "png")


def fits(png: bytes) -> bool:
    """Tell whether a PNG fits the image budget once sent as base64 text.

    Args:
        png (bytes): The file.

    Returns:
        bool: True when its base64 text has at most `MAX_IMAGE_BYTES` characters.
    """
    return len(base64.b64encode(png)) <= MAX_IMAGE_BYTES


def preview_png(tree: dict[str, JsonValue], draw: Draw = draw_png) -> bytes | None:
    """Draw the prepared signal of a tool's output, within the image budget.

    Args:
        tree (dict[str, JsonValue]): The structured content of a result; only one with a
            ``signal`` that reads as a prepared signal, as that of a `PrepPreview` or a
            `ReportedPreview`, gets a picture.
        draw (Draw): Draws the signal at a resolution; replaced in tests.

    Returns:
        bytes | None: The PNG; None for any other output, for a signal with no two finite
            points in a row, or when no resolution fits the budget.
    """
    try:
        signal = PreparedSignal.model_validate(tree.get("signal"))
    except (ValidationError, SpectraFitError):
        return None
    for dpi in RESOLUTIONS:
        try:
            png = draw(signal, dpi)
        except SpectraFitError:
            return None
        if fits(png):
            return png
    return None
