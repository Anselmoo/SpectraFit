"""The notebook views: every result shows itself in a notebook.

`mime_bundle` makes the ``text/plain``, ``text/html`` and, for a figure, ``image/svg+xml``
bundle of any step output or top-level result from its registered view, with the JSON of the
response the MCP tool returns embedded unchanged. In IPython or Jupyter,
``%load_ext spectrafit.notebook`` (or `install` with the shell) registers the views, so a result
displays as its bundle instead of a raw Python repr. Importing this package imports the result
types of every unit; ``import spectrafit`` does not import it.
"""

from spectrafit.notebook._render import field_view
from spectrafit.notebook.views import (
    RESPONSE_MIME,
    MimeBundle,
    Row,
    View,
    install,
    mime_bundle,
    missing_views,
    number_text,
    register_view,
    registered_views,
    view_for,
)

__all__ = [
    "RESPONSE_MIME",
    "MimeBundle",
    "Row",
    "View",
    "field_view",
    "install",
    "load_ipython_extension",
    "mime_bundle",
    "missing_views",
    "number_text",
    "register_view",
    "registered_views",
    "view_for",
]


def load_ipython_extension(ipython: object) -> None:
    """Register the views when IPython runs ``%load_ext spectrafit.notebook``.

    Args:
        ipython (object): The shell that loads the extension.
    """
    install(ipython)
