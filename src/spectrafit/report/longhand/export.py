"""The one Longhand handler every door calls, and the Longhand writer.

`export_longhand` turns one committed ledger target into the text of a Longhand file: it
checks that the target is committed, walks its lineage to the raw signals, finds
the given file of each (the read options are not in the lineage, so the caller gives them)
and locates it: inside the project relative to the root, outside by
absolute path with the warning about a path outside the project and its copy offer returned, never
taken unless ``copy_outside``. The file ends with the annotation log of the project as comment
lines, if the log has an entry. A redacted export (for a snapshot or a crate) refuses while any
input is outside the project. The text depends only on the target, the flavour, the form, the name
and that log: never on the door, the time or where the project lies, so every door gets the same
bytes.

A fit target goes through `build_verification_plan`, the plan builder of the verification
file, so a Longhand export of a fit refuses what closing its report refuses, and also a fit
with profile intervals, which has no Longhand form yet. A signal
target is checked and located here from the public pieces of the project unit.

`write_longhand` writes the text into the project's ``longhand`` folder under an ASCII stem,
never over an existing file and never through a symbolic link; a refusal leaves nothing of
the call behind (mirroring `close_report`). It does not run the file.
"""

import hashlib
import re
from collections.abc import Sequence
from pathlib import Path, PurePosixPath
from typing import Final, assert_never

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from spectrafit.errors import SpectraFitError
from spectrafit.fitting import FitResult
from spectrafit.project.annotation_export import log_comments, tell_of_notes
from spectrafit.project.annotations import AnnotationLog
from spectrafit.project.hashing import ContentHash, content_hash, names_of, stored_id
from spectrafit.project.identities import result_digest
from spectrafit.project.ledger import RunLedger
from spectrafit.project.paths import (
    OutsideProject,
    ProjectRoot,
    file_sha256,
    is_real_folder,
    undo_created,
)
from spectrafit.project.recipe import BrokenLineage, Lineage, Workspace, lineage_of
from spectrafit.project.session import ANNOTATIONS_FILE, STATE_FOLDER
from spectrafit.project.store import write_new_file
from spectrafit.project.tiers import ModelledResult, PreparedSignal, RawSignal
from spectrafit.reading import read_columns
from spectrafit.reading.columns import resolve_table
from spectrafit.report.longhand.emit import LONGHAND_FOLDER
from spectrafit.report.longhand.ir import Flavour, Form, Program
from spectrafit.report.longhand.layout import render_program
from spectrafit.report.longhand.program import (
    FitSection,
    LonghandPlan,
    LonghandRefusedError,
    RawFacts,
    api_program,
    standalone_program,
    with_log,
)
from spectrafit.report.longhand.targets import EXCLUDED_TYPES, TargetKind
from spectrafit.report.verify import (
    ColumnsSource,
    VerificationInput,
    VerificationRefusedError,
    build_verification_plan,
    commit_first,
    locator_of,
    profiled_names,
)
from spectrafit.schema import Document, StoredName

_STEM: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
_FILE_NAME_PATTERN: Final[str] = r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}\.(py|ipynb)$"
"""A Longhand file name: a plain ASCII stem with ``.py`` or ``.ipynb``."""
_STEM_TAIL: Final[int] = 12


class LonghandText(BaseModel):
    """The text of one Longhand file, as every door returns it.

    Attributes:
        text (str): The file's text.
        sha256 (ContentHash): Hash of its UTF-8 bytes.
        file_name (str): The name the file must be saved under; a notebook searches for it.
        outside (tuple[OutsideProject, ...]): Inputs outside the project, each with the
            warning that was logged and the copy offer; empty when all are inside.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str = Field(min_length=1)
    sha256: ContentHash
    file_name: str = Field(pattern=_FILE_NAME_PATTERN)
    outside: tuple[OutsideProject, ...]


class WrittenLonghand(BaseModel):
    """A Longhand file `write_longhand` wrote.

    Attributes:
        relative (str): Project-relative POSIX path.
        sha256 (ContentHash): Hash of the file's bytes.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    relative: str = Field(min_length=1)
    sha256: ContentHash


def file_name_of(target: ContentHash, form: Form, name: str | None) -> str:
    """Name a Longhand file: the stem asked for, or one made from the target id.

    Args:
        target (ContentHash): The target's content id.
        form (Form): Script or notebook.
        name (str | None): A stem of ASCII letters, digits, ``_`` and ``-``; None names the
            file after the target.

    Returns:
        str: ``<stem>.py`` or ``<stem>.ipynb``.

    Raises:
        LonghandRefusedError: If the stem is not a plain ASCII stem.
    """
    stem = "longhand-" + target.removeprefix("sha256:")[:_STEM_TAIL] if name is None else name
    if _STEM.fullmatch(stem) is None:
        problem = "the file name is not a plain stem"
        raise LonghandRefusedError(
            problem, "use ASCII letters, digits, '_' and '-', at most 64, without an extension"
        )
    match form:
        case "script":
            return PurePosixPath(stem).with_suffix(".py").name
        case "notebook":
            return PurePosixPath(stem).with_suffix(".ipynb").name
        case _:
            assert_never(form)


def _arrays_sha256(raw: RawSignal) -> str:
    """Hash the axis and the values of a raw signal as little-endian float64 bytes.

    Args:
        raw (RawSignal): The raw signal.

    Returns:
        str: The hex digest.
    """
    data = (
        np.asarray(raw.axis, dtype="<f8").tobytes() + np.asarray(raw.values, dtype="<f8").tobytes()
    )
    return hashlib.sha256(data).hexdigest()


def _facts(raw: Document) -> RawFacts:
    if not isinstance(raw, RawSignal):
        problem = "a root of the target is not a raw signal"
        raise LonghandRefusedError(problem, "commit the target again")
    return RawFacts(arrays_sha256=_arrays_sha256(raw), has_sigma=raw.sigma is not None)


def _own_ledger(project: ProjectRoot, ledger: RunLedger) -> None:
    """Require the run ledger of this project, inside its real ``.spectrafit`` folder.

    Args:
        project (ProjectRoot): The project.
        ledger (RunLedger): The given ledger.

    Raises:
        LonghandRefusedError: If ``.spectrafit`` is a link or the ledger lies elsewhere.
    """
    own = project.root / STATE_FOLDER
    if not is_real_folder(project, PurePosixPath(STATE_FOLDER)) or not (
        ledger.path.resolve().is_relative_to(own.resolve())
    ):
        problem = "the run ledger is not the ledger of this project"
        raise LonghandRefusedError(problem, "pass the run ledger in the project's .spectrafit")


def _require_committed(signal: RawSignal | PreparedSignal, ledger: RunLedger) -> None:
    """Require a committed signal: a prepared one with a ``stored`` ledger entry.

    A raw signal cannot pass `commit_result` (it has no steps): the store is its trust root,
    unless the ledger flagged it as not stored when it was read. The ledger names a signal by
    its stored id, which a migration does not change, or by its present content id
    if it was committed again since.

    Args:
        signal (RawSignal | PreparedSignal): The stored signal, as the workspace reads it.
        ledger (RunLedger): The project's run ledger.

    Raises:
        LonghandRefusedError: If a prepared signal has no ``stored`` entry, or a raw signal
            carries a ledger flag.
    """
    content_id = stored_id(signal)
    entries = ledger.entries()
    if isinstance(signal, RawSignal):
        if any(flag.content_id == content_id for entry in entries for flag in entry.flags):
            problem = "the raw signal was not stored when it was read (run ledger flag)"
            raise LonghandRefusedError(problem, "read the file again and store the signal")
        return
    committed_as = {content_id, content_hash(signal)}
    if not any(entry.stored and entry.content_id in committed_as for entry in entries):
        problem = "the prepared signal is kept in the project, but not committed"
        raise LonghandRefusedError(problem, commit_first(content_id))


def _input(
    raw: RawSignal, sources: Sequence[ColumnsSource], project: ProjectRoot
) -> tuple[VerificationInput, OutsideProject | None]:
    """Find and locate the given file that reads to a raw signal.

    The input carries the table the read resolved (`resolve_table`), never ``"auto"``, so the
    standalone flavour splits the rows as the read did.

    Args:
        raw (RawSignal): The raw signal.
        sources (Sequence[ColumnsSource]): The given files.
        project (ProjectRoot): The project.

    Returns:
        tuple[VerificationInput, OutsideProject | None]: The input, and the outside file with
            its warning and offer when it is outside.

    Raises:
        LonghandRefusedError: If no given file reads to the raw signal.
    """
    wanted = content_hash(raw)
    for source in sources:
        if not source.file.is_file() or file_sha256(source.file) != raw.source.sha256:
            continue
        data = source.file.read_bytes()
        try:
            read = read_columns(data, path=raw.source.path, options=source.options)
        except SpectraFitError:
            continue
        table = resolve_table(data, raw.source.path, source.options.table)
        options = source.options.model_copy(update={"table": table})
        for position, signal in enumerate(read.signals):
            if content_hash(signal) == wanted:
                located = project.locate(source.file)
                entry = VerificationInput(
                    locator=locator_of(located),
                    source_path=raw.source.path,
                    sha256=located.sha256,
                    options=options,
                    signal=position,
                    content_id=wanted,
                )
                return entry, located if isinstance(located, OutsideProject) else None
    problem = "no given file reads to the raw signal from " + raw.source.path
    raise LonghandRefusedError(problem, "pass the data file and the options it was read with")


def _lineage(document: Document, workspace: Workspace) -> Lineage:
    """Walk a prepared document's lineage.

    Args:
        document (Document): The document.
        workspace (Workspace): Resolves the lineage.

    Returns:
        Lineage: The lineage.

    Raises:
        LonghandRefusedError: If the lineage is broken.
    """
    found = lineage_of(document, workspace)
    if isinstance(found, BrokenLineage):
        problem = "the target cannot be rebuilt: " + found.reason
        raise LonghandRefusedError(problem, "commit the target again")
    return found


def _checked_outputs(names: tuple[StoredName, ...], lineage: Lineage) -> tuple[ContentHash, ...]:
    """Give the content id each step output must have when the file makes it again.

    Args:
        names (tuple[StoredName, ...]): `LonghandPlan.names`.
        lineage (Lineage): The lineage of the prepared signal.

    Returns:
        tuple[ContentHash, ...]: The ids at this code's schema, in step order.
    """
    if not names:
        return lineage.step_outputs
    return tuple(name.view_id for name in names[len(lineage.recipe.roots) :])


def _signal_plan(
    kind: TargetKind,
    signal: RawSignal | PreparedSignal,
    *,
    workspace: Workspace,
    project: ProjectRoot,
    sources: Sequence[ColumnsSource],
) -> tuple[LonghandPlan, tuple[OutsideProject, ...]]:
    """Plan a raw or prepared signal target.

    Args:
        kind (TargetKind): ``raw_signal`` or ``prepared_signal``.
        signal (RawSignal | PreparedSignal): The committed signal.
        workspace (Workspace): Resolves the lineage.
        project (ProjectRoot): The project.
        sources (Sequence[ColumnsSource]): The given files.

    Returns:
        tuple[LonghandPlan, tuple[OutsideProject, ...]]: The plan and the outside files.

    Raises:
        LonghandRefusedError: If the lineage is broken or a root has no given file.
    """  # noqa: DOC502  # raised by the helpers this function calls
    if isinstance(signal, RawSignal):
        raws: tuple[Document, ...] = (signal,)
        steps = ()
        outputs: tuple[ContentHash, ...] = ()
        names = names_of(raws)
    else:
        found = _lineage(signal, workspace)
        raws = tuple(workspace.fetch(root.content_id) for root in found.recipe.roots)
        steps = found.recipe.steps
        between = [workspace.fetch(output) for output in found.step_outputs[:-1]]
        names = names_of([*raws, *between, signal])
        outputs = _checked_outputs(names, found)
    facts = tuple(_facts(raw) for raw in raws)
    located = [_input(raw, sources, project) for raw in raws if isinstance(raw, RawSignal)]
    plan = LonghandPlan(
        kind=kind,
        target=stored_id(signal),
        inputs=tuple(entry for entry, _ in located),
        raws=facts,
        steps=steps,
        outputs=outputs,
        names=names,
        fitted=None,
        fit=None,
        expected=result_digest(signal),
    )
    return plan, tuple(outside for _, outside in located if outside is not None)


class _PlannedFit(BaseModel):
    """The plan of a fit target and what planning it created.

    Attributes:
        plan (LonghandPlan): The plan.
        outside (tuple[OutsideProject, ...]): The inputs outside the project.
        copied (tuple[Path, ...]): Copies of outside files this call made.
        created (tuple[Path, ...]): Folders this call created for them.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    plan: LonghandPlan
    outside: tuple[OutsideProject, ...]
    copied: tuple[Path, ...]
    created: tuple[Path, ...]


def _fit_plan(  # noqa: PLR0913  # the inputs of build_verification_plan
    fit: FitResult,
    stored: ModelledResult,
    *,
    project: ProjectRoot,
    workspace: Workspace,
    ledger: RunLedger,
    sources: Sequence[ColumnsSource],
    copy_outside: bool,
) -> _PlannedFit:
    """Plan a fit target through the plan builder of the verification file.

    Args:
        fit (FitResult): The fit the stored result was made from.
        stored (ModelledResult): The stored result.
        project (ProjectRoot): The project.
        workspace (Workspace): Resolves the stored documents and the lineage.
        ledger (RunLedger): The project's run ledger.
        sources (Sequence[ColumnsSource]): The given files.
        copy_outside (bool): Accept the copy offer of every outside file.

    Returns:
        _PlannedFit: The plan, the outside files, and the copies and folders made.

    Raises:
        LonghandRefusedError: If the result holds profile intervals, which the Longhand form does
            not compute, or what `build_verification_plan` refuses, with its reason.
    """
    if profiled_names(stored) is not None:
        problem = "a fit with profile intervals has no Longhand form yet"
        raise LonghandRefusedError(problem, "export the same fit without a profile")
    try:
        planned = build_verification_plan(
            fit,
            stored,
            project=project,
            workspace=workspace,
            ledger=ledger,
            sources=sources,
            copy_outside=copy_outside,
        )
    except VerificationRefusedError as error:
        raise LonghandRefusedError(error.problem, error.next_step) from error
    plan = planned.plan
    raws: tuple[Document, ...] = (workspace.fetch(stored.parents[0]),)
    outputs: tuple[ContentHash, ...] = ()
    if plan.steps:
        found = _lineage(raws[0], workspace)
        outputs = _checked_outputs(plan.names, found)
        raws = tuple(workspace.fetch(root.content_id) for root in found.recipe.roots)
    section = FitSection(
        model=plan.model,
        settings=plan.settings,
        operation=plan.operation,
        units=dict(plan.units),
        conditions=plan.conditions,
        parameters=stored.parameters,
        rss=fit.outcome.rss,
    )
    longhand = LonghandPlan(
        kind="modelled_result",
        target=stored_id(stored),
        inputs=plan.inputs,
        raws=tuple(_facts(raw) for raw in raws),
        steps=plan.steps,
        outputs=outputs,
        names=plan.names,
        fitted=plan.fitted,
        fit=section,
        expected=plan.expected,
    )
    return _PlannedFit(
        plan=longhand,
        outside=planned.outside,
        copied=planned.copied,
        created=planned.created,
    )


def _not_a_target(document: Document) -> str:
    """Say why a stored document is no Longhand target.

    Args:
        document (Document): The document.

    Returns:
        str: The problem, with the reason of `EXCLUDED_TYPES`.
    """
    reason = EXCLUDED_TYPES.get(document.DOC_TYPE, "it is not a ledger target")
    return "a " + document.DOC_TYPE + " cannot be exported: " + reason


def refuse_joint(document: Document) -> None:
    """Refuse a fit of several signals: a Longhand file repeats the fit of one.

    Every way to a Longhand file asks this before it asks for a model or a commit, so a joint
    fit always gets this one answer.

    Args:
        document (Document): The document to export.

    Raises:
        LonghandRefusedError: If the document is the result of a joint fit.
    """
    if isinstance(document, ModelledResult) and len(document.parents) > 1:
        problem = "a joint fit cannot be exported as longhand"
        next_step = (
            "write its steps as Python calls with sf recipe export --target RESULT_ID --to python"
        )
        raise LonghandRefusedError(problem, next_step)


def _planned(  # noqa: PLR0913  # one keyword per input of the handler
    target: ContentHash,
    *,
    project: ProjectRoot,
    workspace: Workspace,
    ledger: RunLedger,
    sources: Sequence[ColumnsSource],
    fit: FitResult | None,
    copy_outside: bool,
) -> _PlannedFit:
    """Check that a target is committed and plan it.

    Every document is read from the object store, never from the session's memory; there a joint
    fit is only looked up to be refused before anyone commits it for the export.

    Args:
        target (ContentHash): Content id of the stored target.
        project (ProjectRoot): The project.
        workspace (Workspace): Resolves the stored documents and the lineage.
        ledger (RunLedger): The project's run ledger.
        sources (Sequence[ColumnsSource]): The data files the raw signals were read from.
        fit (FitResult | None): For a fit target, the fit the stored result was made from.
        copy_outside (bool): Accept the copy offer of every outside file (fit targets).

    Returns:
        _PlannedFit: The plan, the outside inputs and what accepted copies created.

    Raises:
        LonghandRefusedError: If the target is not stored, is no target kind, is not
            committed, has a broken lineage or a root without a given file, is a joint fit,
            or is a fit target without its fit.
    """
    _own_ledger(project, ledger)
    held = workspace.documents.get(target)
    if held is not None:
        refuse_joint(held)
    store = workspace.store
    if store is None or not store.contains(target):
        problem = "the target is not stored, so it is not committed"
        raise LonghandRefusedError(problem, "commit the target before exporting it")
    workspace = workspace.model_copy(update={"documents": {}})
    document = workspace.fetch(target)
    refuse_joint(document)
    match document:
        case RawSignal() | PreparedSignal():
            _require_committed(document, ledger)
            kind: TargetKind = (
                "raw_signal" if isinstance(document, RawSignal) else "prepared_signal"
            )
            plan, outside = _signal_plan(
                kind, document, workspace=workspace, project=project, sources=sources
            )
            return _PlannedFit(plan=plan, outside=outside, copied=(), created=())
        case ModelledResult():
            if fit is None:
                problem = "the target is a fit result, and `model` is missing"
                next_step = (
                    "give as `model` the model you fitted with (--model @model.json on the "
                    "command line), and its `settings` if they were not the default"
                )
                raise LonghandRefusedError(problem, next_step)
            return _fit_plan(
                fit,
                document,
                project=project,
                workspace=workspace,
                ledger=ledger,
                sources=sources,
                copy_outside=copy_outside,
            )
        case _:
            next_step = "export a raw or prepared signal or a fit result"
            raise LonghandRefusedError(_not_a_target(document), next_step)


def plan_longhand(  # noqa: PLR0913  # one keyword per input of the handler
    target: ContentHash,
    *,
    project: ProjectRoot,
    workspace: Workspace,
    ledger: RunLedger,
    sources: Sequence[ColumnsSource],
    fit: FitResult | None = None,
) -> LonghandPlan:
    """Plan the Longhand file of one committed target; nothing is copied or written.

    Args:
        target (ContentHash): Content id of the stored target.
        project (ProjectRoot): The project.
        workspace (Workspace): Resolves the stored documents and the lineage.
        ledger (RunLedger): The project's run ledger; a commit is read here.
        sources (Sequence[ColumnsSource]): The data files the raw signals were read from.
        fit (FitResult | None): For a fit target, the fit the stored result was made from.

    Returns:
        LonghandPlan: The plan both flavours are written from.
    """
    return _planned(
        target,
        project=project,
        workspace=workspace,
        ledger=ledger,
        sources=sources,
        fit=fit,
        copy_outside=False,
    ).plan


def export_longhand(  # noqa: PLR0913  # one keyword per input of the one handler
    target: ContentHash,
    *,
    flavour: Flavour,
    form: Form,
    project: ProjectRoot,
    workspace: Workspace,
    ledger: RunLedger,
    sources: Sequence[ColumnsSource],
    fit: FitResult | None = None,
    name: str | None = None,
    redacted: bool = False,
    copy_outside: bool = False,
) -> LonghandText:
    """Write the text of the Longhand file of one committed target; nothing is run.

    The annotation log is read from the project itself, so no door can leave it out.

    Args:
        target (ContentHash): Content id of the stored target.
        flavour (Flavour): ``api`` or ``standalone``.
        form (Form): Script or notebook.
        project (ProjectRoot): The project.
        workspace (Workspace): Resolves the stored documents and the lineage.
        ledger (RunLedger): The project's run ledger; a commit is read here.
        sources (Sequence[ColumnsSource]): The data files the raw signals were read from.
        fit (FitResult | None): For a fit target, the fit the stored result was made from.
        name (str | None): File stem; None names the file after the target.
        redacted (bool): For a snapshot or a crate: refuse while any input is outside.
        copy_outside (bool): Accept the copy offer of every outside file (fit targets).

    Returns:
        LonghandText: The text, its sha256, its file name and the outside inputs.

    Raises:
        LonghandRefusedError: If the target is not stored, is no target kind, is not
            committed, has a broken lineage or a root without a given file; a joint fit; a fit
            target without its fit; a bad name; an outside input of a redacted export; or what the
            flavour cannot write.
        LogError: If the annotation log of the project is damaged; nothing is copied then.
    """  # noqa: DOC502  # raised by the helpers this function calls
    file_name = file_name_of(target, form, name)
    log = AnnotationLog(path=project.root / STATE_FOLDER / ANNOTATIONS_FILE)
    comments = log_comments(log)
    planned = _planned(
        target,
        project=project,
        workspace=workspace,
        ledger=ledger,
        sources=sources,
        fit=fit,
        copy_outside=copy_outside,
    )
    try:
        _refuse_outside(
            redacted=redacted,
            outside=planned.outside,
            copies=planned.plan.kind == "modelled_result",
        )
        program = _program(planned.plan, flavour=flavour, form=form, file_name=file_name)
        text = render_program(with_log(program, comments))
    except BaseException:
        undo_created(project, planned.copied, planned.created)
        raise
    digest = "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()
    tell_of_notes("\n".join(comments))
    return LonghandText(text=text, sha256=digest, file_name=file_name, outside=planned.outside)


def _refuse_outside(*, redacted: bool, outside: tuple[OutsideProject, ...], copies: bool) -> None:
    """Refuse a redacted export while an input stays outside the project.

    Args:
        redacted (bool): Whether the export is redacted.
        outside (tuple[OutsideProject, ...]): The inputs outside the project.
        copies (bool): Whether the export can accept the copy offer (fit targets only).

    Raises:
        LonghandRefusedError: If the export is redacted and an input is outside.
    """
    if redacted and outside:
        problem = "a redacted export references no file outside the project"
        next_step = (
            "accept the copy of every outside input into the project (copy_outside)"
            if copies
            else "copy the file into the project, read it from there and commit again"
        )
        raise LonghandRefusedError(problem, next_step)


def _program(plan: LonghandPlan, *, flavour: Flavour, form: Form, file_name: str) -> Program:
    match flavour:
        case "api":
            return api_program(plan, form=form, file_name=file_name)
        case "standalone":
            return standalone_program(plan, form=form, file_name=file_name)
        case _:
            assert_never(flavour)


def _plain_name(file_name: str) -> None:
    """Require a plain ASCII stem with ``.py`` or ``.ipynb``, again, right before a write.

    Args:
        file_name (str): The name.

    Raises:
        LonghandRefusedError: If it is not a plain stem with a Longhand suffix.
    """
    if re.fullmatch(_FILE_NAME_PATTERN, file_name, flags=re.ASCII) is None:
        problem = "the file name is not a plain stem with .py or .ipynb"
        raise LonghandRefusedError(problem, "export again; the writer never leaves its folder")


def _real_longhand_folder(project: ProjectRoot) -> None:
    """Require a ``longhand`` folder that is no symbolic link and stays inside the project.

    Args:
        project (ProjectRoot): The project.

    Raises:
        LonghandRefusedError: If the folder is or passes a link, or leaves the project.
    """
    if not is_real_folder(project, PurePosixPath(LONGHAND_FOLDER)):
        problem = LONGHAND_FOLDER + " is or passes a symbolic link, or leaves the project"
        raise LonghandRefusedError(problem, "make it a real folder inside the project")


def write_longhand(export: LonghandText, *, project: ProjectRoot) -> WrittenLonghand:
    """Write a Longhand file into the project's ``longhand`` folder.

    The folder must be a real folder inside the project, checked before the write; a taken
    name is refused, and a refusal removes the folder if this call created it.

    Args:
        export (LonghandText): The text from `export_longhand`.
        project (ProjectRoot): The project.

    Returns:
        WrittenLonghand: Where the file is and its hash.

    Raises:
        LonghandRefusedError: If the name is not a plain stem, the folder is or passes a
            link, or the name is taken.
    """  # the folder check raises in its helper
    _plain_name(export.file_name)
    folder = project.root / LONGHAND_FOLDER
    _real_longhand_folder(project)
    path = folder / export.file_name
    if path.exists() or path.is_symlink():
        problem = LONGHAND_FOLDER + "/" + export.file_name + " already exists"
        raise LonghandRefusedError(
            problem, "pass another name; a Longhand file is never overwritten"
        )
    created: list[Path] = []
    if not folder.exists():
        folder.mkdir()
        created.append(folder)
    try:
        _real_longhand_folder(project)
        write_new_file(path, export.text.encode("utf-8"))
    except FileExistsError as error:
        undo_created(project, (), created)
        problem = LONGHAND_FOLDER + "/" + export.file_name + " appeared while writing"
        raise LonghandRefusedError(problem, "pass another name") from error
    except BaseException:
        undo_created(project, (), created)
        raise
    return WrittenLonghand(
        relative=LONGHAND_FOLDER + "/" + export.file_name, sha256=file_sha256(path)
    )


__all__ = [
    "LonghandText",
    "WrittenLonghand",
    "export_longhand",
    "file_name_of",
    "plan_longhand",
    "write_longhand",
]
