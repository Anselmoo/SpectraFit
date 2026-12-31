"""The Longhand export as a view step: the CLI, the notebook and MCP reach `export_longhand` here.

`LonghandExport` names a committed target by content id and the data files of its raw
signals as `ProjectPath` values. The library runner (`run_view_step`)
resolves every path under the bound session's policy before the step runs: under `STRICT`
(MCP) only portable project-relative paths are admitted, so an outside input is refused and no
absolute path reaches an agent.

A step receives no project, only ``fetch``; the ledger and session checks are those of
`spectrafit.report.bound`. A
fit target names its model and settings; the step fits the stored fitted signal again in
process, and `export_longhand` refuses unless that fit makes the stored result.

The step returns the text, its sha256 and the file name and writes nothing: a view, so MCP
writes no file. The door that called and the time are not inputs of the text, so every door
value gives the same bytes for one target.

Every generated door reaches the step through `run_view_step`: the ``report_export_longhand``
MCP tool with the server's bound session, the ``sf report export-longhand`` command with
``--project`` (or `SPECTRAFIT_PROJECT`) and ``spectrafit.export_longhand`` with ``project=``.
Unbound, the runner's path walk refuses the step before it runs, with
`ProjectBindingError`, because ``ledger`` is a `ProjectPath`.
"""

from typing import ClassVar, override

from pydantic import BaseModel, ConfigDict, Field, field_validator

from spectrafit.fitting import (
    FitRequest,
    FitResult,
    FitSettings,
    TrfSettings,
    fit_data_from_signal,
    fit_spectrum,
)
from spectrafit.model.components import FitModel
from spectrafit.project.hashing import ContentHash
from spectrafit.project.session import ProjectSession
from spectrafit.project.tiers import ModelledResult, PreparedSignal, RawSignal
from spectrafit.reading import ColumnsOptions
from spectrafit.report.bound import LEDGER, bound_session, own_ledger
from spectrafit.report.longhand.export import LonghandText, export_longhand, refuse_joint
from spectrafit.report.longhand.ir import Flavour, Form
from spectrafit.report.longhand.program import LonghandRefusedError
from spectrafit.report.verify import ColumnsSource
from spectrafit.show.result_step import refit_of_stored
from spectrafit.steps import Door, Effect, FetchDocument, Step, Unit, register_step
from spectrafit.steps.paths import ProjectPath


class LonghandSource(BaseModel):
    """A data file a raw signal of the target was read from, and how it was read.

    Attributes:
        path (ProjectPath): The file, as the client gave it.
        options (ColumnsOptions): The options it was read with.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    path: ProjectPath
    options: ColumnsOptions


@register_step
class LonghandExport(Step):
    """Export one committed target as a Longhand file; a view, it writes nothing.

    Attributes:
        target (ContentHash): Content id of the stored target.
        flavour (Flavour): ``api`` (SpectraFit's public names) or ``standalone``.
        form (Form): A jupytext percent script or a notebook.
        sources (tuple[LonghandSource, ...]): The data files of the target's raw signals.
        ledger (ProjectPath): The bound project's run ledger; only the default is admitted.
        model (FitModel | None): For a fit target, which needs it, the model with its start values.
        settings (FitSettings): For a fit target, the solver settings.
        name (str | None): File stem; None names the file after the target.
        redacted (bool): Refuse while any input lies outside the project.
    """

    unit: ClassVar[Unit] = "report"
    kind: ClassVar[str] = "export_longhand"
    summary: ClassVar[str] = (
        "Export a committed result of the bound project as a Longhand Python script or "
        "notebook that re-runs it; runs only through the library runner on a bound project. "
        "A fit also needs its `model`."
    )
    output_model: ClassVar[type[BaseModel]] = LonghandText
    effect: ClassVar[Effect] = "view"

    target: ContentHash
    flavour: Flavour = "api"
    form: Form = "script"
    sources: tuple[LonghandSource, ...] = Field(min_length=1)
    ledger: ProjectPath = LEDGER
    model: FitModel | None = None
    settings: FitSettings = TrfSettings()
    name: str | None = None
    redacted: bool = False

    @field_validator("ledger")
    @classmethod
    def _bound_ledger(cls, ledger: ProjectPath) -> ProjectPath:
        """Admit only the bound project's own run ledger (`own_ledger`).

        Args:
            ledger (ProjectPath): The path as given.

        Returns:
            ProjectPath: The same path.
        """
        return own_ledger(ledger)

    def _fit(self, session: ProjectSession) -> FitResult | None:
        """Fit the stored fitted signal of a fit target again with the given model.

        Args:
            session (ProjectSession): The project.

        Returns:
            FitResult | None: The fit, or None when no model is given.

        Raises:
            LonghandRefusedError: If the target is a joint fit, no fit result, or not the fit
                of a stored signal.
        """
        if self.model is None:
            return None
        stored = session.fetch(self.target)
        refuse_joint(stored)
        if not isinstance(stored, ModelledResult):
            problem = "a model is given, but the target is not a fit result"
            raise LonghandRefusedError(problem, "give a model only for a fit result")
        signal = session.fetch(stored.parents[0])
        if not isinstance(signal, RawSignal | PreparedSignal):
            problem = "the fitted document of the target is not a signal"
            raise LonghandRefusedError(problem, "export a fit of a stored signal")
        request = FitRequest(
            model=self.model, data=fit_data_from_signal(signal), settings=self.settings
        )
        with refit_of_stored(session, self.target, asked=(self.model, self.settings)):
            return fit_spectrum(request)

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> LonghandText:
        """Write the Longhand text of the target.

        Args:
            fetch (FetchDocument | None): The bound session's fetch; it names the project.
            door (Door): Unused: the text is the same from every door.

        Returns:
            LonghandText: The text, its sha256, the file name and the outside inputs.
        """
        session = bound_session(fetch, self.ledger, LonghandRefusedError)
        sources = tuple(
            ColumnsSource(file=source.path.path, options=source.options) for source in self.sources
        )
        return export_longhand(
            self.target,
            flavour=self.flavour,
            form=self.form,
            project=session.project,
            workspace=session.workspace,
            ledger=session.runs,
            sources=sources,
            fit=self._fit(session),
            name=self.name,
            redacted=self.redacted,
        )
