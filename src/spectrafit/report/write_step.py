"""The report folder of a stored fit as a `files` step: every door writes it here.

`WriteReport` takes the fit result stored last, or a named one, builds its report with the plot of
the fit in it and plans the files of a bundle (`bundle_contents`), the ones `write_bundle` writes.
It writes nothing itself: the commit puts exactly the planned bytes into one new folder directly
below the project folder and records the operation with the name and hash of every file. The project
unit refuses a folder that is not empty or that the project uses itself.
"""

from pathlib import Path
from typing import ClassVar, Final, override

from pydantic import BaseModel, Field, field_validator

from spectrafit.project.annotation_export import tell_of_notes
from spectrafit.project.session import ANNOTATIONS_FILE, ProjectBindingError, ProjectSession
from spectrafit.report.build_step import report_with_plot
from spectrafit.report.bundle import bundle_contents
from spectrafit.show.result_step import stored_choice
from spectrafit.steps import Door, Effect, FetchDocument, Step, Unit, register_step
from spectrafit.steps.files import FileContent, FileContents

MAX_FOLDER_BYTES: Final = 200
"""The longest folder name. Common file systems take 255 bytes; some, encrypted ones, take fewer."""


@register_step
class WriteReport(Step):
    """Write the report of a stored fit, with its plot, into a new folder of the project.

    Attributes:
        target (str): A signal label, a file (project path or name) or the content id of a stored
            result; empty for the result stored last.
        title (str): Title of the report; empty names the fitted signal and its file.
        folder (str): Name of the folder, directly below the project folder; new or empty. One
            closing slash, as a shell completes it, is left out.
    """

    unit: ClassVar[Unit] = "report"
    kind: ClassVar[str] = "write_report"
    summary: ClassVar[str] = (
        "Write the report of a stored fit with its plot into a new folder of the project: HTML, "
        "Markdown, notebook, tables and figure files. Without target, the newest stored result."
    )
    output_model: ClassVar[type[BaseModel]] = FileContents
    effect: ClassVar[Effect] = "files"

    target: str = ""
    title: str = ""
    folder: str = Field(default="report", min_length=1)

    @field_validator("folder")
    @classmethod
    def _without_slash(cls, folder: str) -> str:
        """Take the closing slash away and refuse a name a file system may not hold.

        Args:
            folder (str): The name as given.

        Returns:
            str: The name.

        Raises:
            ValueError: If it is longer than `MAX_FOLDER_BYTES`.
        """
        if (size := len(folder.encode())) > MAX_FOLDER_BYTES:
            message = f"a folder name has at most {MAX_FOLDER_BYTES} bytes, this one has {size}"
            raise ValueError(message)
        return folder.removesuffix("/")

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> FileContents:
        """Plan the files of the report folder; nothing is written.

        Args:
            fetch (FetchDocument | None): The bound session's fetch; it names the project.
            door (Door): The door that called; the report names it.

        Returns:
            FileContents: Every file of the bundle below the folder, the checksum list last; with a
                warning where the report is written without its plot.

        Raises:
            ProjectBindingError: No project is bound.
        """
        session = getattr(fetch, "__self__", None)
        if not isinstance(session, ProjectSession):
            problem = "a report folder is written into a project, and none is bound"
            raise ProjectBindingError(problem, "pass the project that holds the stored fit")
        chosen = stored_choice(session, self.target)
        signals = "; ".join(signal.text() for signal in chosen.signals)
        report, left_out = report_with_plot(
            session,
            chosen.content_id,
            title=self.title.strip() or f"Fit of {signals}",
            value_label=chosen.value_label,
            door=door,
        )
        files = bundle_contents(report, annotations=session.annotations)
        return FileContents(
            files=tuple(
                FileContent(path=f"{self.folder}/{name}", data=data) for name, data in files.items()
            ),
            warnings=() if left_out is None else (left_out,),
            own_folder=self.folder,
        )

    @override
    def check_written(self, paths: tuple[Path, ...]) -> None:
        """Tell of the notes that go out with the folder, once it is written.

        Args:
            paths (tuple[Path, ...]): The written files, absolute, in write order.
        """
        (log,) = (path for path in paths if path.name == ANNOTATIONS_FILE)
        tell_of_notes(log.read_text(encoding="utf-8"))
