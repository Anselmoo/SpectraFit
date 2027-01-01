"""The close of a fit report as a `files` step: the CLI, the notebook and MCP reach it here.

`CloseReport` names a committed fit result by content id, the model and settings it was fitted
with, and the data files of its raw signals as `ProjectPath` values.
The library runner resolves every path under the bound session's policy before the step runs:
under `STRICT` (MCP) only portable project-relative paths are admitted.

`run` fits the stored fitted signal again in process, requires that fit to make the stored
result, and plans the verification file(s) with `verification_files`, the planning half of
`close_report`: the same names and the same bytes, so the library, the CLI and MCP write one
file with one sha256. It writes nothing and starts no process. The commit writes the planned
bytes into ``verification/`` and then calls `check_written`, which runs every written file in a
fresh process (`check_verification_files`); a file that does not verify is removed with every
folder the commit created, and no Operation is appended.

The fit is named as `LonghandExport` names it (``target``, ``model``, ``settings``), since a
`FitResult` is not a stored document. There is no ``copy_outside`` field: `PlannedWrites` lists
no copies, and at MCP an outside path is refused before the step runs. ``forms`` is
an ordered tuple, so the plan hash is the same in every process.
"""

from pathlib import Path
from typing import ClassVar, override

from pydantic import BaseModel, Field, field_validator

from spectrafit.fitting import (
    FitRequest,
    FitResult,
    FitSettings,
    TrfSettings,
    fit_data_from_signal,
    fit_spectrum,
)
from spectrafit.model.components import FitModel
from spectrafit.project.annotation_export import tell_of_notes
from spectrafit.project.hashing import ContentHash
from spectrafit.project.session import ProjectSession
from spectrafit.project.tiers import ModelledResult, PreparedSignal, RawSignal
from spectrafit.report.bound import LEDGER, bound_session, own_ledger
from spectrafit.report.longhand.step import LonghandSource
from spectrafit.report.verify import (
    VERIFICATION_FOLDER,
    ColumnsSource,
    FileForm,
    VerificationRefusedError,
    check_verification_files,
    noted_lines,
    verification_files,
)
from spectrafit.show.result_step import refit_of_stored
from spectrafit.steps import Door, Effect, FetchDocument, Step, Unit, register_step
from spectrafit.steps.files import FileContent, FileContents
from spectrafit.steps.paths import ProjectPath


@register_step
class CloseReport(Step):
    """Close the report of a committed fit: plan its verification file(s); the commit writes.

    Attributes:
        target (ContentHash): Content id of the stored fit result.
        sources (tuple[LonghandSource, ...]): The data files of its raw signals.
        ledger (ProjectPath): The bound project's run ledger; only the default is admitted.
        model (FitModel): The model with the start values the result was fitted from.
        settings (FitSettings): The solver settings it was fitted with.
        forms (tuple[FileForm, ...]): Which files, each once; the script by default.
        name (str | None): File stem; None names the files after the stored result.
    """

    unit: ClassVar[Unit] = "report"
    kind: ClassVar[str] = "close_report"
    summary: ClassVar[str] = (
        "Close the report of a committed fit of the bound project: write its verification "
        "script (a notebook on request) and run it in a fresh process."
    )
    output_model: ClassVar[type[BaseModel]] = FileContents
    effect: ClassVar[Effect] = "files"

    target: ContentHash
    sources: tuple[LonghandSource, ...] = Field(min_length=1)
    ledger: ProjectPath = LEDGER
    model: FitModel
    settings: FitSettings = TrfSettings()
    forms: tuple[FileForm, ...] = Field(default=("script",), min_length=1)
    name: str | None = None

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

    @field_validator("forms")
    @classmethod
    def _each_form_once(cls, forms: tuple[FileForm, ...]) -> tuple[FileForm, ...]:
        """Refuse a form named twice, so one input has one plan hash.

        Args:
            forms (tuple[FileForm, ...]): The forms as given.

        Returns:
            tuple[FileForm, ...]: The same forms.

        Raises:
            ValueError: If a form appears twice.
        """
        if len(set(forms)) != len(forms):
            message = "forms names a form twice"
            raise ValueError(message)
        return forms

    def _fitted(self, session: ProjectSession) -> tuple[FitResult, ModelledResult]:
        """Fit the stored fitted signal of the target again with the given model.

        Args:
            session (ProjectSession): The project.

        Returns:
            tuple[FitResult, ModelledResult]: The fit and the stored result.

        Raises:
            VerificationRefusedError: If the target is not a fit result of one stored signal.
        """
        stored = session.fetch(self.target)
        if not isinstance(stored, ModelledResult) or len(stored.parents) != 1:
            problem = "the target is not a fit result of one signal"
            raise VerificationRefusedError(problem, "close the report of a stored fit result")
        signal = session.fetch(stored.parents[0])
        if not isinstance(signal, RawSignal | PreparedSignal):
            problem = "the fitted document of the target is not a signal"
            raise VerificationRefusedError(problem, "close the report of a fit of a signal")
        request = FitRequest(
            model=self.model, data=fit_data_from_signal(signal), settings=self.settings
        )
        with refit_of_stored(session, self.target, asked=(self.model, self.settings)):
            return fit_spectrum(request), stored

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> FileContents:
        """Plan the verification file(s) of the target; nothing is written or run.

        Args:
            fetch (FetchDocument | None): The bound session's fetch; it names the project.
            door (Door): Unused: the files are the same from every door.

        Returns:
            FileContents: Each file under ``verification/`` with its bytes, the script first.
        """
        session = bound_session(fetch, self.ledger, VerificationRefusedError)
        result, stored = self._fitted(session)
        sources = tuple(
            ColumnsSource(file=source.path.path, options=source.options) for source in self.sources
        )
        files = verification_files(
            result,
            stored,
            project=session.project,
            workspace=session.workspace,
            ledger=session.runs,
            sources=sources,
            forms=frozenset(self.forms),
            name=self.name,
        )
        return FileContents(
            files=tuple(
                FileContent(path=f"{VERIFICATION_FOLDER}/{file_name}", data=data)
                for file_name, data in files
            )
        )

    @override
    def check_written(self, paths: tuple[Path, ...]) -> None:
        """Run every written file in a fresh process, then tell of the notes that go out with them.

        A file that does not verify refuses. Every file of a commit carries the same log, so the
        first one is counted.

        Args:
            paths (tuple[Path, ...]): The written files, absolute, in write order.
        """
        check_verification_files(paths)
        tell_of_notes(noted_lines(paths[0]))
