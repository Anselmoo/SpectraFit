"""The bound project of a report step: its run ledger and its session.

A report step that reads committed documents receives no project, only ``fetch``: the library
runner passes the bound session's ``fetch``, whose session is the project. Its ``ledger`` field
admits only the default ``.spectrafit/runs.jsonl``, and the resolved path must be the bound
project's own run ledger, no symbolic link, under every policy: a ledger linked to another
project would otherwise make the step read that project. `LonghandExport` and `CloseReport`
share these checks.
"""

from typing import Final

from spectrafit.errors import SpectraFitError
from spectrafit.project.session import RUNS_FILE, STATE_FOLDER, ProjectSession
from spectrafit.steps import FetchDocument
from spectrafit.steps.paths import ProjectPath

LEDGER: Final = ProjectPath.model_validate(STATE_FOLDER + "/" + RUNS_FILE)
"""The one ``ledger`` value a report step admits: the bound project's run ledger."""


def own_ledger(ledger: ProjectPath) -> ProjectPath:
    """Admit only the bound project's own run ledger, as a field validator does.

    Args:
        ledger (ProjectPath): The path as given.

    Returns:
        ProjectPath: The same path.

    Raises:
        ValueError: If it is not ``.spectrafit/runs.jsonl``.
    """
    if ledger.given != LEDGER.given:
        message = "ledger must be " + LEDGER.given + ", the bound project's run ledger"
        raise ValueError(message)
    return ledger


def bound_session(
    fetch: FetchDocument | None, ledger: ProjectPath, refused: type[SpectraFitError]
) -> ProjectSession:
    """Find the bound project and require that the run ledger is its own, not a link.

    Args:
        fetch (FetchDocument | None): What the runner passed; the bound session's fetch.
        ledger (ProjectPath): The step's resolved ``ledger`` field.
        refused (type[SpectraFitError]): The step's refusal, raised with a problem and a next
            step.

    Returns:
        ProjectSession: The bound project with its stores and ledger.

    Raises:
        SpectraFitError: ``refused``, if there is no bound session, or the run ledger is a
            link or does not resolve to the bound project's own ledger.
    """  # noqa: DOC502  # `refused` is the class the caller passes
    bound = getattr(fetch, "__self__", None)
    if not isinstance(bound, ProjectSession):
        problem = "the step runs only on a bound project"
        raise refused(problem, "run it through run_view_step on a bound project")
    own = bound.runs.path
    root = bound.project.root.resolve()
    if (
        own.is_symlink()
        or not own.resolve().is_relative_to(root)
        or ledger.path.resolve() != own.resolve()
    ):
        problem = "the run ledger is a symbolic link or not the bound project's own ledger"
        raise refused(problem, "replace the link with the project's own ledger")
    return bound
