"""The notebook renderer: SpectraFit's own anywidget on d3 draws a `FigureSpec`.

`figure_view` gives an anywidget whose one synced trait, ``spec``, is the figure's JSON as
`FigureSpec.model_dump_json` writes it. Its front end is the ES module bundled from
``plotlib/`` (`spectrafit.show._widget_esm`): d3 is used there only to map the spec's limits to
pixels, and every tick the widget draws is a tick of the spec with the spec's label. So the
widget draws the same limits and tick values as the matplotlib path of the CLI;
neither renderer computes one. The view is a plain `anywidget.AnyWidget` with that trait added,
not a subclass of it.

The bundle carries its sha256; `widget_esm` refuses a bundle that does not match it, so the
code a notebook runs is the code whose digest was recorded. It holds no import and loads nothing
over the network at render.
"""

import base64
import hashlib
from typing import Final

import anywidget
import traitlets

from spectrafit.show._widget_esm import ESM_BASE64, ESM_SHA256
from spectrafit.show.spec import FigureError, FigureSpec

__all__ = ["figure_view", "sent_spec", "widget_esm"]

SPEC_TRAIT: Final = "spec"
"""Name of the synced trait that carries the figure's JSON to the front end."""


def widget_esm() -> str:
    """Give the bundled ES module of the widget front end, checked against its sha256.

    Returns:
        str: The module text.

    Raises:
        FigureError: If the decoded text does not have the recorded sha256; reinstall
            SpectraFit, or in a checkout run ``npm run bundle``.
    """
    text = base64.b64decode("".join(ESM_BASE64)).decode("utf-8")
    if hashlib.sha256(text.encode("utf-8")).hexdigest() != ESM_SHA256:
        problem = "the bundled widget does not match its recorded sha256"
        raise FigureError(problem, "reinstall SpectraFit; in a checkout run `npm run bundle`")
    return text


def figure_view(figure: FigureSpec) -> anywidget.AnyWidget:
    """Give the notebook view of a figure.

    Args:
        figure (FigureSpec): The resolved figure.

    Returns:
        anywidget.AnyWidget: The widget, running the bundled front end, with the figure's JSON
            in its synced ``spec`` trait; displaying it draws the figure with the spec's limits
            and ticks.
    """
    view = anywidget.AnyWidget(_esm=widget_esm())
    view.add_traits(**{SPEC_TRAIT: traitlets.Unicode(figure.model_dump_json()).tag(sync=True)})
    return view


def sent_spec(view: anywidget.AnyWidget) -> str:
    """Give the JSON a view sends to its front end, read back from the synced state.

    Args:
        view (anywidget.AnyWidget): A view made by `figure_view`.

    Returns:
        str: The value of the ``spec`` trait.
    """
    return str(view.get_state(SPEC_TRAIT)[SPEC_TRAIT])
