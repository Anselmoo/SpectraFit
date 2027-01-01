"""The recipe views as view steps: ``sf recipe show``, ``sf recipe export`` and their doors.

`RecipeShow` and `RecipeExport` name a result of the bound project by content id. The library
runner passes the bound session's ``fetch``; the step reads the result's lineage from that
session and writes it with `spectrafit.project.recipe_views.recipe_view`, so the notebook
function, the MCP tool and the CLI command give one text for one result. A result whose
lineage cannot be followed, or a raw signal, which has no steps, is refused.

Every exported form carries the annotation log of the project: TOML and Python end with
it as comment lines, which a reader of the recipe skips, and the two JSON forms hold it under a key
``annotations`` (`spectrafit.project.recipe_views`). `RecipeShow` shows the recipe alone.
"""

from typing import ClassVar, override

from pydantic import BaseModel

from spectrafit.project.annotation_export import ended_with, log_comments, tell_of_notes
from spectrafit.project.hashing import ContentHash
from spectrafit.project.recipe import BrokenLineage, Lineage, lineage_of
from spectrafit.project.recipe_views import RecipeForm, RecipeViewError, recipe_view
from spectrafit.project.session import ProjectBindingError, ProjectSession
from spectrafit.schema.io import MAX_TOML_BYTES
from spectrafit.steps import Door, Effect, FetchDocument, Step, TextView, Unit, register_step


def _session(fetch: FetchDocument | None) -> ProjectSession:
    """Give the bound project a step was started in.

    Args:
        fetch (FetchDocument | None): The bound session's fetch.

    Returns:
        ProjectSession: The session.

    Raises:
        ProjectBindingError: If no bound session's fetch was passed.
    """
    session = getattr(fetch, "__self__", None)
    if not isinstance(session, ProjectSession):
        problem = "a recipe is read only from a result of a bound project"
        raise ProjectBindingError(problem, "bind the project of the result and call it again")
    return session


def _lineage(session: ProjectSession, target: str) -> Lineage:
    """Read the lineage of a result of the bound project.

    Args:
        session (ProjectSession): The bound project.
        target (str): The result's content id.

    Returns:
        Lineage: Its lineage.

    Raises:
        RecipeViewError: If the lineage stops before the raw signals, or the result is one.
    """
    found = lineage_of(session.fetch(target), session.workspace)
    if isinstance(found, BrokenLineage):
        problem = f"the recipe of {target} cannot be read: {found.reason}"
        raise RecipeViewError(problem, "name a result made by steps from stored raw signals")
    return found


def _toml_with_log(session: ProjectSession, lineage: Lineage) -> str:
    """Write the TOML view with the annotation log of the project at its end.

    Args:
        session (ProjectSession): The bound project.
        lineage (Lineage): The lineage of a result of it.

    Returns:
        str: The TOML text; the view alone if the project has no annotation.

    Raises:
        RecipeViewError: If the log makes the text longer than a recipe reader accepts.
        LogError: If the log is damaged.
    """  # noqa: DOC502  # LogError by log_comments
    view = recipe_view(lineage, "toml")
    comments = log_comments(session.annotations)
    text = ended_with(view, comments)
    if comments and len(text.encode()) > MAX_TOML_BYTES:
        problem = f"the recipe with the annotation log is longer than {MAX_TOML_BYTES} bytes"
        raise RecipeViewError(problem, "show the recipe instead, it leaves the log out")
    tell_of_notes("\n".join(comments))
    return text


@register_step
class RecipeShow(Step):
    """Show the recipe of a result as its TOML view; a view, it writes nothing.

    Attributes:
        target (ContentHash): Content id of a result of the bound project.
    """

    unit: ClassVar[Unit] = "project"
    kind: ClassVar[str] = "recipe_show"
    summary: ClassVar[str] = (
        "Show the recipe of a result of the bound project as TOML: its steps, their inputs and "
        "parameters, read from the result's lineage."
    )
    output_model: ClassVar[type[BaseModel]] = TextView
    effect: ClassVar[Effect] = "view"

    target: ContentHash

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> TextView:
        """Write the TOML view of the result's recipe.

        Args:
            fetch (FetchDocument | None): The bound session's fetch; it names the project.
            door (Door): Unused: the view is the same from every door.

        Returns:
            TextView: The TOML view.
        """
        return TextView(text=recipe_view(_lineage(_session(fetch), self.target), "toml"))


@register_step
class RecipeExport(Step):
    """Export the recipe of a result as TOML, Python, MCP calls or a graph; a view.

    Attributes:
        target (ContentHash): Content id of a result of the bound project.
        to (RecipeForm): The view; TOML by default.
    """

    unit: ClassVar[Unit] = "project"
    kind: ClassVar[str] = "recipe_export"
    summary: ClassVar[str] = (
        "Export the recipe of a result of the bound project as TOML, Python notebook calls, "
        "MCP tool calls or a graph; each converts back without loss."
    )
    output_model: ClassVar[type[BaseModel]] = TextView
    effect: ClassVar[Effect] = "view"

    target: ContentHash
    to: RecipeForm = "toml"

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> TextView:
        """Write the chosen view of the result's recipe.

        Args:
            fetch (FetchDocument | None): The bound session's fetch; it names the project.
            door (Door): Unused: the view is the same from every door.

        Returns:
            TextView: The view with the annotation log of the project.
        """
        session = _session(fetch)
        lineage = _lineage(session, self.target)
        if self.to == "toml":
            return TextView(text=_toml_with_log(session, lineage))
        return TextView(text=recipe_view(lineage, self.to, session.annotations))
