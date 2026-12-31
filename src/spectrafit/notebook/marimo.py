"""The marimo adapter: a chain of steps as a reactive notebook.

In marimo a cell that calls ``sf.<kind>(...)`` and names its inputs by the outputs of other cells
(``sf.mask(source=merged.content_id, ...)``) is a node of marimo's own cell graph: a step takes
every input as an argument, so the variables of the cells hold all the dependencies. Editing a
cell re-runs the cells below it, and ``python notebook.py`` runs the same graph without an editor.
marimo does both; SpectraFit has no reactive runtime, and this module holds no graph, schedule or
state. It gives the two things a chain needs from marimo itself:

* `notebook_project` binds the project of the notebook's folder, so the editor and a headless run
  work on the same project from any current folder, and so does a notebook run inside another one;
  call it in a cell of its own, not in the setup block, which a headless run executes before marimo
  runs a cell, nor in a module the notebook imports;
* `show` puts the registered view of a result into the output of a cell.

With marimo's ``on_cell_change = "lazy"`` the cells below an edit wait instead of running. marimo
holds them as stale and its editor marks their outputs so; a view cannot mark itself, because its
cell did not run, and following the cells here would be a second reactive runtime.

Read the session's own lists (``project.operations``) in no cell another cell depends on: marimo
follows variables, not what a step wrote to the project.

This is the only module that imports marimo, and only when one of its functions is called:
importing it works without the ``marimo`` extra, calling a function then raises
`MarimoExtraMissingError`, which names the install command.

A notebook::

    with app.setup:
        import spectrafit as sf
        from spectrafit.notebook.marimo import notebook_project, show


    @app.cell
    def _():
        project = notebook_project()
        return (project,)


    @app.cell
    def _(project, signals):
        cleaned = sf.despike(source=signals.content_ids[0], method=hampel, project=project)
        show(cleaned)
        return (cleaned,)
"""

import inspect
from pathlib import Path
from typing import TYPE_CHECKING, Final

from pydantic import BaseModel

from spectrafit.errors import SpectraFitError
from spectrafit.notebook._notices import show_notices
from spectrafit.notebook.views import mime_bundle
from spectrafit.project.session import ProjectBindingError, ProjectSession, open_project
from spectrafit.steps.extras import install_hint
from spectrafit.steps.paths import PathPolicy

if TYPE_CHECKING:
    from marimo import Html

__all__ = ["MarimoExtraMissingError", "notebook_project", "show"]

_PROBLEM: Final = "the marimo adapter needs marimo, which the optional marimo extra provides"

_CELL_MODES: Final = ("edit", "run", "script")
"""marimo's modes while it runs a cell; without one it reports None, or ``test`` under pytest."""


class MarimoExtraMissingError(SpectraFitError, ImportError):
    """The optional ``marimo`` extra is not installed, so the marimo adapter cannot run."""


def notebook_project() -> ProjectSession:
    """Bind the project in the folder of the running notebook, as `spectrafit.open_project` does.

    The notebook is the one whose cell calls: marimo gives the globals of a cell the name
    ``__main__`` and the file of its notebook. The current folder is not used, so the editor and
    a headless run of one notebook bind one project. Neither is marimo's `notebook_dir`, which
    names the outer notebook when a cell of it calls ``App.run()`` of another one. Binding writes
    nothing. From then on an export that carries notes says so below its cell (`show_notices`).

    Returns:
        ProjectSession: The bound project; pass it as ``project=`` to each step.

    Raises:
        MarimoExtraMissingError: The ``marimo`` extra is not installed.
        ProjectBindingError: No cell is running (the setup block of a headless run, or no
            notebook at all); the caller is not a cell but a module the notebook imports, whose
            file is not the notebook's; the notebook has no file yet; or its folder is no
            project.
    """
    try:
        import marimo  # noqa: PLC0415  # optional extra, see the module docstring
    except ImportError as error:
        raise MarimoExtraMissingError(_PROBLEM, install_hint("marimo")) from error
    if marimo.app_meta().mode not in _CELL_MODES:
        problem = "no marimo cell is running, so the folder of the notebook is not known"
        raise ProjectBindingError(problem, "call notebook_project() in a cell, not in app.setup")
    here = inspect.currentframe()
    caller = {} if here is None or here.f_back is None else here.f_back.f_globals
    if caller.get("__name__") != "__main__":
        problem = "notebook_project() was not called by a cell, so the notebook is not known"
        step = "call notebook_project() in a cell, not in app.setup or an imported module"
        raise ProjectBindingError(problem, step)
    notebook = caller.get("__file__")
    if notebook is None:
        problem = "the notebook has no file yet, so it has no project folder"
        raise ProjectBindingError(problem, "save the notebook in a project folder and run it again")
    project = open_project(Path(notebook).parent, policy=PathPolicy.LOCATE)
    show_notices()
    return project


def show(result: BaseModel) -> "Html":
    """Show a result in a marimo cell as its registered view.

    The HTML is the ``text/html`` of `spectrafit.notebook.mime_bundle`, unchanged, a figure
    included as inline SVG. It is the one representation a marimo output shows: marimo would lay
    out a bundle of several as tabs, the same picture twice for a figure. The others, such as
    ``text/plain``, are in ``mime_bundle(result)``.

    Args:
        result (BaseModel): The output of a step, or any result with a view.

    Returns:
        'Html': marimo's element; the last expression of a cell displays it. A result without a
            registered view is left to marimo's own display.

    Raises:
        MarimoExtraMissingError: The ``marimo`` extra is not installed.
    """
    try:
        import marimo  # noqa: PLC0415  # optional extra, see the module docstring
    except ImportError as error:
        raise MarimoExtraMissingError(_PROBLEM, install_hint("marimo")) from error
    bundle = mime_bundle(result)
    return marimo.as_html(result) if bundle is None else marimo.Html(bundle.html)
