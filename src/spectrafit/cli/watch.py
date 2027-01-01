"""The library half of ``sf watch``: wire the watch loop to read, fit and commit.

`spectrafit.project.watch` polls and records but knows no reader or solver, because the project
unit lies below them. This module, above them, makes the function the loop calls for a file that
became stable: read the file with the given column options, fit each signal it holds with the
given model and store each result with a commit, which replays it in a fresh process. A file thus
makes one stored run per signal, and one `WatchTick` names it. A file whose axis looks like the
wrong column is looked at only: it waits, and nothing of it is stored. This module prints nothing;
`run_watch` returns the reports and the adapter writes them.
"""

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Final

from spectrafit.errors import KEPT, SpectraFitError
from spectrafit.model.components import FitModel
from spectrafit.project.hashing import ContentHash
from spectrafit.project.operations import ReadSignals
from spectrafit.project.session import ProjectSession, resolve_step_paths
from spectrafit.project.watch import (
    DEFAULT_INTERVAL_SECONDS,
    MIN_STABLE_POLLS,
    SignalFailure,
    SignalWarning,
    Submit,
    SubmitOutcome,
    TickReport,
    WatchError,
    watch_loop,
)
from spectrafit.reading.columns import ColumnsOptions
from spectrafit.steps.paths import ProjectPath

_LOG: Final = logging.getLogger(__name__)


def submit_with(session: ProjectSession, options: ColumnsOptions, model: FitModel) -> Submit:
    """Make the function that turns one stable file into stored runs.

    Args:
        session (ProjectSession): The bound project.
        options (ColumnsOptions): How the file's columns are read.
        model (FitModel): The model every signal is fitted with.

    Returns:
        Submit: Reads the file, fits each signal and commits each result; returns the
            stored results and the signals that failed, or why the file has to wait.
    """
    from spectrafit import _facade as sf  # noqa: PLC0415 -- `sf --help` imports no unit
    from spectrafit.reading.read_step import Read  # noqa: PLC0415 -- `sf --help` imports no unit

    def submit(path: Path, sha256: ContentHash) -> SubmitOutcome:
        """Look at one file, then read, fit and commit it, unless it has to wait.

        The first read stores nothing and shows whether the axis looks like the wrong column.
        Each signal is fitted and committed on its own (`_fit_and_store`). A read hashes the
        bytes it takes, so a file replaced after the poll hashed it is refused here.

        Args:
            path (Path): The file, inside the project.
            sha256 (ContentHash): The hash the poll decided on.

        Returns:
            SubmitOutcome: The stored results, and the signals that failed; or the warning about
                the axis for a file that waits.
        """
        relative = ProjectPath.model_validate(path.relative_to(session.project.root).as_posix())
        look = resolve_step_paths(Read(path=relative, options=options), project=session).run()
        _require_same_bytes(path, look, sha256)
        if look.axis_warnings:
            told = " ".join(f"{w.kind}: {w.message}" for w in look.axis_warnings)
            return SubmitOutcome(waits=told, labels=look.labels)
        signals = sf.read(path=relative, options=options, project=session)
        _require_same_bytes(path, signals, sha256)
        outcome = _fit_and_store(session, signals, model)
        return _with_read_warnings(path, signals, outcome)

    return submit


def _require_same_bytes(path: Path, read: ReadSignals, sha256: ContentHash) -> None:
    """Refuse a read of other bytes than those the poll decided on.

    Args:
        path (Path): The file that was read.
        read (ReadSignals): What the read made of it.
        sha256 (ContentHash): The hash the poll decided on.

    Raises:
        WatchError: The file changed in between.
    """
    if any(signal.source.sha256 != sha256 for signal in read.signals):
        problem = f"{path.name} changed after the poll decided on it"
        raise WatchError(problem, "it is taken again once it is stable")


def _with_read_warnings(path: Path, read: ReadSignals, outcome: SubmitOutcome) -> SubmitOutcome:
    """Add the warnings of a read to what the submit made, named by the file.

    A file that stored no run reports failures only, so the warnings go into one failure there:
    a file read as a table that could be another format may have failed because of that. A read
    that warns about the axis does not come here, since its file waits.

    Args:
        path (Path): The file that was read.
        read (ReadSignals): What the read stored.
        outcome (SubmitOutcome): The stored results, failures and warnings of the fits.

    Returns:
        SubmitOutcome: The outcome with one warning per warning of the read, with the file's
            name as signal; if it holds no result, one failure per warning instead.
    """
    if not read.warnings:
        return outcome
    if not outcome.results:
        reasons = tuple(
            SignalFailure(signal=path.name, reason=f"{w.kind}: {w.message}") for w in read.warnings
        )
        return outcome.model_copy(update={"failures": (*outcome.failures, *reasons)})
    shown = (SignalWarning(signal=path.name, kind=w.kind, message=w.message) for w in read.warnings)
    return outcome.model_copy(update={"warnings": (*shown, *outcome.warnings)})


def _fit_and_store(session: ProjectSession, read: ReadSignals, model: FitModel) -> SubmitOutcome:
    """Fit and commit each signal; a signal that fails does not stop the rest.

    A fit is stored as `sf fit` and `sf commit` store it, also when the engine reports no
    convergence or the fit has warnings; each warning it shows (`FitResult.shown_warnings`) is
    returned, so the watch shows it as `sf fit` does and no wrong result is stored silently.
    A watch is a series, so no fit is repeated from other start values.

    Args:
        session (ProjectSession): The bound project.
        read (ReadSignals): The stored signals of one file, with their labels if it has a header.
        model (FitModel): The model.

    Returns:
        SubmitOutcome: The stored results, each signal that failed with its reason, and the
            warnings of the stored fits.
    """
    from spectrafit import _facade as sf  # noqa: PLC0415 -- `sf --help` imports no unit

    names = read.labels or tuple(str(number) for number in range(1, len(read.content_ids) + 1))
    stored: list[ContentHash] = []
    failures: list[SignalFailure] = []
    warnings: list[SignalWarning] = []
    for name, source in zip(names, read.content_ids, strict=True):
        try:
            fitted = sf.fit(source=source, model=model, project=session, start_check=False)
            if fitted.result_id is None:
                failures.append(SignalFailure(signal=name, reason="the fit gave no result"))
                continue
            stored.append(sf.commit(target=fitted.result_id, project=session).target)
            warnings += [
                SignalWarning(signal=name, kind=shown.kind, message=shown.message)
                for shown in fitted.shown_warnings
            ]
        except SpectraFitError as error:
            _LOG.warning("watch: signal %s failed: %s", name, error, extra=KEPT)
            failures.append(SignalFailure(signal=name, reason=str(error)))
    return SubmitOutcome(results=tuple(stored), failures=tuple(failures), warnings=tuple(warnings))


def run_watch(  # noqa: PLR0913  # the folder, pattern, rhythm, reading and model of one watch
    session: ProjectSession,
    folder: str,
    options: ColumnsOptions,
    model: FitModel,
    *,
    pattern: str = "*",
    stable_polls: int = MIN_STABLE_POLLS,
    interval: float = DEFAULT_INTERVAL_SECONDS,
    ticks: int | None = None,
    on_tick: Callable[[TickReport], None] | None = None,
) -> tuple[TickReport, ...]:
    """Watch a folder of the project and fit each new stable file.

    Args:
        session (ProjectSession): The bound project.
        folder (str): The folder, project-relative.
        options (ColumnsOptions): How the files' columns are read.
        model (FitModel): The model every signal is fitted with.
        pattern (str): File name glob.
        stable_polls (int): Polls a file must look the same in; at least 2.
        interval (float): Seconds between polls.
        ticks (int | None): Polls to make; None runs until interrupted.
        on_tick (Callable[[TickReport], None] | None): Called after each tick.

    Returns:
        tuple[TickReport, ...]: One report per tick made.
    """
    return watch_loop(
        session,
        folder,
        submit_with(session, options, model),
        pattern=pattern,
        stable_polls=stable_polls,
        interval=interval,
        ticks=ticks,
        on_tick=on_tick,
    )
