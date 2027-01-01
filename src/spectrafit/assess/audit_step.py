"""The consistency audit as a view step: the CLI, the notebook and MCP reach it here.

`AuditConsistency` names the runs to audit by the content ids of their stored fit results, in
run order. A step receives no project, only ``fetch``: the library runner (`run_view_step`)
passes the bound session's ``fetch``, whose session is the project the step reads. The logic is
`audit_consistency`; the step only finds the session and calls it, so every door gives one audit
for one set of runs.
"""

from typing import ClassVar, override

from pydantic import BaseModel, Field

from spectrafit.assess.audit import ConsistencyAudit, audit_consistency
from spectrafit.project.hashing import ContentHash
from spectrafit.project.session import ProjectBindingError, ProjectSession
from spectrafit.steps import Door, Effect, FetchDocument, Step, Unit, register_step


@register_step
class AuditConsistency(Step):
    """Audit runs of the bound project for method breaks; a view, it writes nothing.

    Attributes:
        runs (tuple[ContentHash, ...]): Content ids of stored fit results, in run order, at
            least one.
    """

    unit: ClassVar[Unit] = "assess"
    kind: ClassVar[str] = "audit_consistency"
    summary: ClassVar[str] = (
        "Audit runs of the bound project for method breaks (calibration, normalisation, "
        "recipe, solver), each naming the two runs it splits; needs a bound project. It compares "
        "only fits of a prepared signal, with the signal and the fit both stored by commit."
    )
    output_model: ClassVar[type[BaseModel]] = ConsistencyAudit
    effect: ClassVar[Effect] = "view"

    runs: tuple[ContentHash, ...] = Field(min_length=1)

    @override
    def run(
        self, fetch: FetchDocument | None = None, *, door: Door = "library"
    ) -> ConsistencyAudit:
        """Audit the runs of the project whose ``fetch`` the runner passed.

        Args:
            fetch (FetchDocument | None): The bound session's fetch; it names the project.
            door (Door): Unused: the audit is the same from every door.

        Returns:
            ConsistencyAudit: The audit.

        Raises:
            ProjectBindingError: If no bound session's fetch was passed.
        """
        session = getattr(fetch, "__self__", None)
        if not isinstance(session, ProjectSession):
            problem = "the audit runs only on a bound project"
            raise ProjectBindingError(problem, "run it through run_view_step on a bound project")
        return audit_consistency(session, self.runs)
