"""A user fits their own file end to end: read, then fit, from the notebook and the CLI.

The file is a CSV with a header row: one Gaussian on a linear background with seeded noise.
`sf.read` stores it, `sf.fit` fits the stored signal with a model, and the fit recovers the
truth within 2 sigma; the same through ``sf read read`` and ``sf fit fit``. A fit from a bound
project is recorded by one Operation and not stored; `sf.commit` (``sf project
commit``) replays it in a fresh process and stores it under its ``result_id``. Across
CLI processes the commit rebuilds the result by re-running the recorded fit and stores it only if
the content id matches. That id closes the report (``sf.close_report``, ``sf report
close-report``), whose verification file verifies in a fresh isolated process. A fit that does
not replay, or whose re-run makes another result, is not stored.
"""

import hashlib
import json
import logging
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Final

import numpy as np
import pytest
from pydantic import BaseModel, JsonValue
from scipy.optimize import curve_fit

import spectrafit as sf
from spectrafit.cli import _exit_codes as codes
from spectrafit.cli import app, run_cli
from spectrafit.errors import SpectraFitError
from spectrafit.fitting import FitResult, FitSettings, FittedParameter, TrfSettings, values_of
from spectrafit.fitting.fit_step import Fit
from spectrafit.fitting.run import fit_signal, modelled_result
from spectrafit.fitting.types import FitError
from spectrafit.model.components import FitModel, GaussianPeak, LinearBackground, ParameterSpec
from spectrafit.model.expression_check import ExpressionCheckStep
from spectrafit.prep.base import read_signal
from spectrafit.project import commit_step, operations
from spectrafit.project.commit import Storing
from spectrafit.project.commit_step import CommitCandidate, ProjectCommit, find_candidate
from spectrafit.project.hashing import NUMERICS_EPOCH, content_hash, plan_hash, plan_preimage
from spectrafit.project.ledger import LedgerBusyError, RunEntry, RunLedger
from spectrafit.project.operation_log import Operation, OperationLog, operation_of
from spectrafit.project.operations import DryRun, consent_text, planned_commit
from spectrafit.project.recipe import LineageError, Recipe, Workspace, document_of
from spectrafit.project.registry import REGISTRY
from spectrafit.project.replay import ReplayFailure, replay_recipe
from spectrafit.project.session import (
    PROJECT_ENV,
    ProjectBindingError,
    ProjectSession,
    init_project,
)
from spectrafit.project.store import ObjectStore
from spectrafit.project.tiers import ModelledResult, OperationRef, Signal
from spectrafit.reading.columns import ColumnsOptions, TableFormat
from spectrafit.report.longhand.step import LonghandSource
from spectrafit.report.verify import EXIT_VERIFIED
from spectrafit.schema import Document, Registry, Stored, canonical_json
from spectrafit.schema.document import MigrationChain, MigrationStep
from spectrafit.steps import Door, FetchDocument, Step
from spectrafit.steps.paths import ProjectPath

SRC: Final = Path(sf.__file__).resolve().parent

AMPLITUDE: Final = 5.0
CENTER: Final = 7110.0
SIGMA: Final = 1.2
SLOPE: Final = 0.01
INTERCEPT: Final = 0.3 - SLOPE * 7100.0
OPTIONS: Final = ColumnsOptions(
    table=TableFormat(delimiter=",", header_rows=1), axis_unit="eV", value_unit="a.u."
)
PEAK: Final = GaussianPeak(
    id="p1",
    amplitude=ParameterSpec(value=4.0),
    center=ParameterSpec(value=7109.5),
    sigma=ParameterSpec(value=1.0, min=0.01),
)
LINE: Final = LinearBackground(
    id="bg", slope=ParameterSpec(value=0.0), intercept=ParameterSpec(value=0.0)
)
MODEL: Final = FitModel(components=(PEAK, LINE))


@pytest.fixture(autouse=True)
def _unbound(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(PROJECT_ENV, raising=False)


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """A project holding the user's ``spectrum.csv``: a Gaussian, a linear background, noise.

    Returns:
        Path: The folder, initialised as a project.
    """
    folder = tmp_path / "project"
    folder.mkdir()
    x = np.linspace(7100.0, 7120.0, 201)
    peak = AMPLITUDE * np.exp(-0.5 * ((x - CENTER) / SIGMA) ** 2)
    y = peak + INTERCEPT + SLOPE * x + np.random.default_rng(7).normal(0.0, 0.05, x.size)
    lines = ["energy,intensity", *(f"{a:.3f},{b:.6f}" for a, b in zip(x, y, strict=True))]
    (folder / "spectrum.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    init_project(folder)
    return folder


def _recovered(result: FitResult) -> tuple[bool, ...]:
    """Whether every parameter, peak and line, lies within 2 sigma of the truth.

    Returns:
        tuple[bool, ...]: One verdict per parameter: amplitude, centre, sigma, slope, intercept.
    """
    peak, line = values_of(result, PEAK), values_of(result, LINE)
    return (
        _near(peak.amplitude, AMPLITUDE),
        _near(peak.center, CENTER),
        _near(peak.sigma, SIGMA),
        _near(line.slope, SLOPE),
        _near(line.intercept, INTERCEPT),
    )


def _near(cell: FittedParameter, true: float) -> bool:
    return cell.engine_sigma is not None and abs(cell.value - true) <= 2 * cell.engine_sigma


def test_a_user_reads_and_fits_their_csv_in_the_notebook(root: Path) -> None:
    session = sf.open_project(root)
    signals = sf.read(
        path=ProjectPath.model_validate("spectrum.csv"), options=OPTIONS, project=session
    )
    result = sf.fit(source=signals.content_ids[0], model=MODEL, project=session)
    assert result.outcome.success
    assert result.stationarity.passed
    assert _recovered(result) == (True,) * 5
    assert [op.kind for op in session.operations.entries()] == ["read", "fit"]


def test_a_user_reads_and_fits_their_csv_from_the_cli(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    read = ("read", "read", "--project", str(root), "--path", "spectrum.csv")
    assert (
        run_cli(app, [*read, "--options", OPTIONS.model_dump_json(), "--yes", "--json"]) == codes.OK
    )
    (source,) = json.loads(capsys.readouterr().out)["planned"]["documents"]
    fit = ("fit", "fit", "--project", str(root), "--source", source)
    assert run_cli(app, [*fit, "--model", MODEL.model_dump_json(), "--yes", "--json"]) == codes.OK
    result = FitResult.model_validate_json(capsys.readouterr().out)
    assert result.outcome.success
    assert result.stationarity.passed
    assert _recovered(result) == (True,) * 5


def test_unbound_the_notebook_fit_is_refused_before_it_runs() -> None:
    with pytest.raises(SpectraFitError):
        sf.fit(source="sha256:" + "0" * 64, model=MODEL)


def test_the_fit_door_is_one_call_of_the_fit_unit(root: Path) -> None:
    session = sf.open_project(root)
    signals = sf.read(
        path=ProjectPath.model_validate("spectrum.csv"), options=OPTIONS, project=session
    )
    (source,) = signals.content_ids
    step = Fit(source=source, model=MODEL)
    direct = fit_signal(read_signal(step, source, session.fetch), MODEL)
    door = sf.fit(source=source, model=MODEL, project=session, start_check=False)
    assert door.model_copy(update={"result": None, "result_id": None}) == direct
    assert door.result == modelled_result(
        direct,
        parents=(source,),
        operation=OperationRef(name="fit", digest=plan_hash(step)),
        parent_conditions=((),),
    )


def _closed(root: Path, result_id: str) -> Path:
    """Run the one verification file a closed report wrote, in a fresh isolated process.

    Returns:
        Path: The file, after it verified.
    """
    (script,) = (root / "verification").glob("verify-*.py")
    assert script.name == f"verify-{result_id.removeprefix('sha256:')[:12]}.py"
    finished = subprocess.run(  # noqa: S603  the test's own interpreter on a file the step wrote
        [sys.executable, "-I", str(script)], capture_output=True, text=True, check=False
    )
    assert finished.returncode == EXIT_VERIFIED, finished.stderr
    return script


def _fitted(root: Path) -> tuple[ProjectSession, str]:
    """Read and fit the file in the notebook, in one bound session.

    Returns:
        tuple[ProjectSession, str]: The session and the fit's ``result_id``.
    """
    session = sf.open_project(root)
    signals = sf.read(
        path=ProjectPath.model_validate("spectrum.csv"), options=OPTIONS, project=session
    )
    result = sf.fit(source=signals.content_ids[0], model=MODEL, project=session)
    assert result.result_id is not None
    return session, result.result_id


def _stored_files(session: ProjectSession) -> list[str]:
    return sorted(path.name for path in session.store.root.rglob("*") if path.is_file())


def test_a_notebook_fit_records_the_fit_and_stores_nothing(root: Path) -> None:
    session, target = _fitted(root)
    assert not session.store.contains(target)
    assert session.runs.entries() == ()
    assert [op.kind for op in session.operations.entries()] == ["read", "fit"]


def test_a_notebook_fit_goes_on_to_a_closed_report(root: Path) -> None:
    session, target = _fitted(root)
    committed = sf.commit(target=target, project=session)
    assert committed.target == target
    assert not committed.rebuilt
    assert committed.documents[-1] == target
    assert session.store.contains(target)
    (run,) = session.runs.entries()
    assert run.status == "stored"
    operations_made = session.operations.entries()
    assert [op.kind for op in operations_made] == ["read", "fit", "commit"]
    assert operations_made[-1].run_id == run.run_id
    assert operations_made[-1].origin == "human"
    source = LonghandSource(path=ProjectPath.model_validate("spectrum.csv"), options=OPTIONS)
    sf.close_report(target=target, sources=(source,), model=MODEL, project=session)
    _closed(root, target)


def _cli_fit(root: Path, capsys: pytest.CaptureFixture[str]) -> str:
    """Read the file and fit it through the CLI, each in its own command.

    Returns:
        str: The fit's ``result_id`` as ``sf fit fit --json`` printed it.
    """
    read = ("read", "read", "--project", str(root), "--path", "spectrum.csv")
    assert (
        run_cli(app, [*read, "--options", OPTIONS.model_dump_json(), "--yes", "--json"]) == codes.OK
    )
    (source,) = json.loads(capsys.readouterr().out)["planned"]["documents"]
    fit = ("fit", "fit", "--project", str(root), "--source", source)
    assert run_cli(app, [*fit, "--model", MODEL.model_dump_json(), "--yes", "--json"]) == codes.OK
    return str(json.loads(capsys.readouterr().out)["result_id"])


def test_a_cli_fit_goes_on_to_a_closed_report(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    target = _cli_fit(root, capsys)
    commit = ("project", "commit", "--project", str(root), "--target", target)
    assert run_cli(app, [*commit, "--yes", "--json"]) == codes.OK
    done = json.loads(capsys.readouterr().out)
    assert done["status"] == "committed"
    assert done["planned"]["documents"][-1] == target
    sources = json.dumps([{"path": "spectrum.csv", "options": OPTIONS.model_dump(mode="json")}])
    close = ("report", "close-report", "--project", str(root), "--target", target)
    model = MODEL.model_dump_json()
    assert run_cli(app, [*close, "--sources", sources, "--model", model, "--yes"]) == codes.OK
    _closed(root, target)


def test_the_question_before_a_result_is_stored_says_what_is_stored(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    target = _cli_fit(root, capsys)
    session = sf.open_project(root)
    dry = operations.commit_step(
        ProjectCommit(target=target),
        approval=DryRun(defer_token=True),
        project=session,
        gate=None,
        door="library",
    )
    question = consent_text(dry, ProjectCommit.summary, blob=ProjectCommit.blob).splitlines()
    assert re.fullmatch(
        r"Approve storing this result in the project, with the data and steps it was made from "
        r"\(plan [0-9a-f]{12}\)\?",
        question[0],
    )
    assert dry.planned is not None
    assert len(dry.planned.documents) > 1, "the raw signal is stored beside the result"
    assert dry.planned.documents[-1] == target


def test_a_cli_commit_dry_run_plans_the_result_and_writes_nothing(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    target = _cli_fit(root, capsys)
    session = sf.open_project(root)
    stored_before = _stored_files(session)
    commit = ("project", "commit", "--project", str(root), "--target", target)
    assert run_cli(app, [*commit, "--dry-run", "--json"]) == codes.OK
    planned = json.loads(capsys.readouterr().out)["planned"]
    assert planned["documents"][-1] == target
    assert planned["files"] == []
    assert _stored_files(session) == stored_before
    assert session.runs.entries() == ()
    assert [op.kind for op in session.operations.entries()] == ["read", "fit"]


def test_a_fresh_session_commits_by_re_running_the_recorded_fit(root: Path) -> None:
    _, target = _fitted(root)
    fresh = sf.open_project(root)
    committed = sf.commit(target=target, project=fresh)
    assert committed.rebuilt
    assert fresh.store.contains(target)
    assert [entry.status for entry in fresh.runs.entries()] == ["stored"]


def test_a_commit_whose_re_run_makes_another_result_is_refused_and_stores_nothing(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first, target = _fitted(root)
    stored_before = _stored_files(first)

    def stopped_early(signal: Signal, model: FitModel, _settings: FitSettings) -> FitResult:
        return fit_signal(signal, model, TrfSettings(iteration_limit=1))

    monkeypatch.setattr("spectrafit.fitting.fit_step.fit_signal", stopped_early)
    fresh = sf.open_project(root)
    with pytest.raises(LineageError, match="no recorded step re-runs to") as refused:
        sf.commit(target=target, project=fresh)
    assert [(line.operation_id, line.reason) for line in refused.value.skipped] == [
        (2, "id_differs")
    ]
    assert not fresh.store.contains(target)
    assert _stored_files(fresh) == stored_before
    assert fresh.runs.entries() == ()
    assert [op.kind for op in fresh.operations.entries()] == ["read", "fit"]


def test_a_fit_that_does_not_replay_is_not_stored_and_not_recorded(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session, target = _fitted(root)

    def differs(_recipe: Recipe, _store: ObjectStore) -> ReplayFailure:
        return ReplayFailure(reason="the replayed bytes differ")

    monkeypatch.setattr("spectrafit.project.commit.replay_fresh", differs)
    with pytest.raises(LineageError, match=r"not stored \(not_reproducible\)"):
        sf.commit(target=target, project=session)
    assert not session.store.contains(target)
    assert [op.kind for op in session.operations.entries()] == ["read", "fit"]
    assert [entry.status for entry in session.runs.entries()] == ["not_reproducible"]


@pytest.mark.structural
def test_commit_result_has_one_caller_the_commit_runner() -> None:
    callers = sorted(
        path.relative_to(SRC).as_posix()
        for path in SRC.rglob("*.py")
        if path.name != "commit.py" and "commit_result(" in path.read_text(encoding="utf-8")
    )
    assert callers == ["project/operations.py"]
    text = (SRC / "project" / "operations.py").read_text(encoding="utf-8")
    assert text.count("commit_result(") == 1


def test_sf_commit_reaches_commit_result(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    session, target = _fitted(root)
    calls: list[str] = []
    real = operations.commit_result

    def recording(
        doc: Document,
        workspace: Workspace,
        ledger: RunLedger,
        *,
        storing: Storing | None = None,
        upstream: tuple[str, ...] = (),
    ) -> RunEntry:
        calls.append(content_hash(doc))
        return real(doc, workspace, ledger, storing=storing, upstream=upstream)

    monkeypatch.setattr(operations, "commit_result", recording)
    sf.commit(target=target, project=session)
    assert calls == [target]


def _gaussian_on_line(x: np.ndarray, *parameters: float) -> np.ndarray:
    amplitude, center, sigma, slope, intercept = parameters
    return amplitude * np.exp(-0.5 * ((x - center) / sigma) ** 2) + slope * x + intercept


def test_the_fit_door_matches_scipy_curve_fit_on_the_same_file(root: Path) -> None:
    session = sf.open_project(root)
    signals = sf.read(
        path=ProjectPath.model_validate("spectrum.csv"), options=OPTIONS, project=session
    )
    result = sf.fit(source=signals.content_ids[0], model=MODEL, project=session)
    table = np.loadtxt(root / "spectrum.csv", delimiter=",", skiprows=1)
    start = (4.0, 7109.5, 1.0, 0.0, 0.0)
    best, covariance = curve_fit(_gaussian_on_line, table[:, 0], table[:, 1], p0=start)
    errors = np.sqrt(np.diag(covariance))
    cells = values_of(result, PEAK)
    for cell, value, error in zip(
        (cells.amplitude, cells.center, cells.sigma), best[:3], errors[:3], strict=True
    ):
        assert cell.engine_sigma is not None
        assert abs(cell.value - value) <= 2e-4 * error
        assert cell.engine_sigma == pytest.approx(error, rel=1e-4)


def test_the_fit_door_passes_the_user_settings_to_the_solver(root: Path) -> None:
    session = sf.open_project(root)
    signals = sf.read(
        path=ProjectPath.model_validate("spectrum.csv"), options=OPTIONS, project=session
    )
    stopped = TrfSettings(iteration_limit=1)
    result = sf.fit(source=signals.content_ids[0], model=MODEL, settings=stopped, project=session)
    assert not result.outcome.success


def test_a_failed_operation_append_after_the_store_names_the_stored_run(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session, target = _fitted(root)

    def busy(*_args: object, **_kwargs: object) -> Operation:
        problem = "the operation log is busy"
        raise LedgerBusyError(problem, "try again")

    monkeypatch.setattr(OperationLog, "append", busy)
    with pytest.raises(LedgerBusyError) as refused:
        sf.commit(target=target, project=session)
    (run,) = session.runs.entries()
    assert run.status == "stored"
    assert f"the result is stored as run {run.run_id}" in str(refused.value)
    assert session.store.contains(target)


def test_a_broken_lineage_is_refused_at_the_dry_run_and_writes_nothing(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    session = sf.open_project(root)
    signals = sf.read(
        path=ProjectPath.model_validate("spectrum.csv"), options=OPTIONS, project=session
    )
    (raw,) = signals.content_ids
    commit = ("project", "commit", "--project", str(root), "--target", raw)
    assert run_cli(app, [*commit, "--dry-run", "--json"]) == codes.DATA
    assert "lineage" in capsys.readouterr().err
    assert session.runs.entries() == ()
    assert [op.kind for op in session.operations.entries()] == ["read"]


def test_a_notebook_commit_of_a_broken_lineage_records_the_attempt_and_no_operation(
    root: Path,
) -> None:
    session = sf.open_project(root)
    signals = sf.read(
        path=ProjectPath.model_validate("spectrum.csv"), options=OPTIONS, project=session
    )
    with pytest.raises(LineageError, match=r"not stored \(broken_lineage\)"):
        sf.commit(target=signals.content_ids[0], project=session)
    assert [entry.status for entry in session.runs.entries()] == ["broken_lineage"]
    assert [op.kind for op in session.operations.entries()] == ["read"]


def _planted(session: ProjectSession, *lines: Operation) -> None:
    """Append operation lines as another tool or an edit would leave them.

    Args:
        session (ProjectSession): The bound session whose log gets the lines.
        *lines (Operation): The lines, oldest first.
    """
    with session.operations.path.open("a", encoding="utf-8") as log:
        log.writelines(line.model_dump_json() + "\n" for line in lines)


def _before_result_ids(line: Operation) -> str:
    """Write one line as a release before recorded result ids wrote it: format 2, no ids.

    Returns:
        str: The JSON line, without its newline.
    """
    return line.model_copy(update={"format": 2}).model_dump_json(exclude={"result_ids"})


def _as_written_before_result_ids(session: ProjectSession) -> None:
    """Rewrite the whole log of a session as a release before recorded result ids wrote it.

    Args:
        session (ProjectSession): The bound session whose log is rewritten.
    """
    lines = session.operations.entries()
    session.operations.path.write_text(
        "".join(_before_result_ids(line) + "\n" for line in lines), encoding="utf-8"
    )
    assert not any(line.records_results for line in session.operations.entries())


def test_the_rebuild_skips_recorded_lines_it_cannot_re_run(root: Path) -> None:
    first, target = _fitted(root)
    nowhere = operation_of(
        Fit(source="sha256:" + "0" * 64, model=MODEL), operation_id=3, origin="human"
    )
    real = first.operations.entries()[-1]
    edited = real.model_copy(
        update={
            "operation_id": 4,
            "parameters_json": real.parameters_json.replace(
                '"iteration_limit":200', '"iteration_limit":201'
            ),
        }
    )
    assert edited.parameters_json != real.parameters_json
    unknown = real.model_copy(update={"operation_id": 5, "kind": "no_such_step"})
    invalid = real.model_copy(update={"operation_id": 6, "parameters_json": "{}"})
    _planted(first, nowhere, edited, unknown, invalid)
    fresh = sf.open_project(root)
    committed = sf.commit(target=target, project=fresh)
    assert committed.rebuilt
    assert [entry.status for entry in fresh.runs.entries()] == ["stored"]


def test_a_stored_result_commits_again_from_the_store(root: Path) -> None:
    first, target = _fitted(root)
    sf.commit(target=target, project=first)
    fresh = sf.open_project(root)
    again = sf.commit(target=target, project=fresh)
    assert not again.rebuilt
    assert [entry.status for entry in fresh.runs.entries()] == ["stored", "stored"]


def test_a_hand_built_plan_carries_no_candidate() -> None:
    target = "sha256:" + "1" * 64
    with pytest.raises(TypeError, match="carries its candidate only"):
        CommitCandidate(target=target, documents=(target,), rebuilt=False).candidate()


def test_the_commit_step_refuses_to_run_without_a_bound_session() -> None:
    step = ProjectCommit(target="sha256:" + "1" * 64)
    with pytest.raises(ProjectBindingError, match="only into a bound project"):
        step.run(None)
    with pytest.raises(ProjectBindingError):
        sf.commit(target=step.target)


def test_the_preview_digest_binds_the_lineage() -> None:
    target = "sha256:" + "1" * 64
    plans = (
        CommitCandidate(
            target=target, documents=(target,), spec_key="sha256:" + "a" * 64, rebuilt=False
        ),
        CommitCandidate(
            target=target, documents=(target,), spec_key="sha256:" + "b" * 64, rebuilt=False
        ),
        CommitCandidate(target=target, documents=(target,), broken="no step", rebuilt=False),
    )
    digests = {planned_commit(plan).preview_digest for plan in plans}
    assert len(digests) == len(plans)
    assert planned_commit(plans[0]).documents == (target,)
    assert planned_commit(plans[0]).files == ()


OTHER_MODEL: Final = FitModel(
    components=(PEAK.model_copy(update={"amplitude": ParameterSpec(value=3.0)}), LINE)
)
NO_SUCH_RESULT: Final = "sha256:" + "0" * 64
FITS: Final = 4


def _source_of(session: ProjectSession) -> str:
    """Name the signal the session's first recorded fit read.

    Returns:
        str: Its content id.
    """
    fit = next(op for op in session.operations.entries() if op.kind == "fit")
    return Fit.model_validate_json(fit.parameters_json).source


def _fit_again(session: ProjectSession, model: FitModel) -> str:
    """Fit the session's read signal once more with another model; the fit is recorded only.

    Returns:
        str: The new fit's ``result_id``.
    """
    result = sf.fit(source=_source_of(session), model=model, project=session)
    assert result.result_id is not None
    return result.result_id


def _raising_for(model: FitModel, monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every fit of one model raise `FitError`, as a solver failure would; others run."""

    def fails_for_one_model(signal: Signal, given: FitModel, settings: FitSettings) -> FitResult:
        if given == model:
            problem = "the model is not finite where the check evaluates it"
            raise FitError(problem, "change the start values")
        return fit_signal(signal, given, settings)

    monkeypatch.setattr("spectrafit.fitting.fit_step.fit_signal", fails_for_one_model)


def test_a_newer_fit_whose_re_run_raises_does_not_block_an_older_target(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first, target = _fitted(root)
    _fit_again(first, OTHER_MODEL)
    _as_written_before_result_ids(first)
    _raising_for(OTHER_MODEL, monkeypatch)
    fresh = sf.open_project(root)
    committed = sf.commit(target=target, project=fresh)
    assert committed.rebuilt
    assert fresh.store.contains(target)
    assert [entry.status for entry in fresh.runs.entries()] == ["stored"]


def test_a_refusal_names_the_reason_of_each_skipped_line(
    root: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    first, _ = _fitted(root)
    _fit_again(first, OTHER_MODEL)
    real = first.operations.entries()[1]
    unknown = real.model_copy(update={"operation_id": 4, "kind": "no_such_step"})
    invalid = real.model_copy(update={"operation_id": 5, "parameters_json": "{}"})
    nowhere = operation_of(Fit(source=NO_SUCH_RESULT, model=MODEL), operation_id=6, origin="human")
    _planted(first, unknown, invalid, nowhere)
    _as_written_before_result_ids(first)
    _raising_for(OTHER_MODEL, monkeypatch)
    fresh = sf.open_project(root)
    caplog.set_level(logging.INFO, logger="spectrafit.project.commit_step")
    with pytest.raises(LineageError, match="no recorded step made") as refused:
        sf.commit(target=NO_SUCH_RESULT, project=fresh)
    text = str(refused.value)
    assert "a fit is committed by its result_id, not by the content_id of a summary" in text
    assert "line 6 (fit): input not held" in text
    assert "line 5 (fit): parameters no longer valid" in text
    assert "line 4 (no_such_step): unknown kind" in text
    assert "line 3 (fit): re-run raised FitError" in text
    assert "line 2 (fit): id differs" in text
    assert "lines never re-run: 1 (read)" in text
    assert "makes another result" not in text
    assert [(line.operation_id, line.reason) for line in refused.value.skipped] == [
        (6, "input_not_held"),
        (5, "parameters_invalid"),
        (4, "unknown_kind"),
        (3, "re_run_raised"),
        (2, "id_differs"),
        (1, "not_an_operation"),
    ]
    skipped = [record for record in caplog.records if "skipped" in record.getMessage()]
    assert len(skipped) == 6
    assert {record.levelno for record in skipped} == {logging.INFO}
    assert fresh.runs.entries() == ()


def test_skipped_lines_leave_no_output_by_default(
    root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    first, target = _fitted(root)
    _fit_again(first, OTHER_MODEL)
    _raising_for(OTHER_MODEL, monkeypatch)
    capsys.readouterr()
    sf.commit(target=target, project=sf.open_project(root))
    assert capsys.readouterr() == ("", "")


def _object_file(session: ProjectSession, content_id: str) -> Path:
    digest = content_id.removeprefix("sha256:")
    return session.store.root / "objects" / digest[:2] / f"{digest}.json"


def test_a_stored_object_overwritten_with_another_document_is_refused(root: Path) -> None:
    first, target = _fitted(root)
    sf.commit(target=target, project=first)
    source = _source_of(first)
    _object_file(first, target).write_bytes(_object_file(first, source).read_bytes())
    fresh = sf.open_project(root)
    with pytest.raises(SpectraFitError):
        sf.commit(target=target, project=fresh)
    assert [entry.status for entry in fresh.runs.entries()] == ["stored"]
    assert [op.kind for op in fresh.operations.entries()] == ["read", "fit", "commit"]


def test_a_held_document_with_another_id_is_refused_even_if_the_store_did_not_check(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first, target = _fitted(root)
    source = _source_of(first)
    real_get, real_contains = ObjectStore.get_any, ObjectStore.contains

    def unchecked(self: ObjectStore, content_id: str, registry: Registry) -> Stored[Document]:
        if content_id != target:
            return real_get(self, content_id, registry)
        return real_get(self, source, registry).model_copy(update={"content_id": target})

    def listed(self: ObjectStore, content_id: str) -> bool:
        return content_id == target or real_contains(self, content_id)

    monkeypatch.setattr(ObjectStore, "get_any", unchecked)
    monkeypatch.setattr(ObjectStore, "contains", listed)
    fresh = sf.open_project(root)
    with pytest.raises(LineageError, match=f"the document held under {target} hashes to"):
        sf.commit(target=target, project=fresh)
    assert fresh.runs.entries() == ()
    assert [op.kind for op in fresh.operations.entries()] == ["read", "fit"]


def _with_recorded_parameters(line: Operation, recorded: JsonValue) -> Operation:
    """Rewrite a fit line with other recorded parameters and the plan hash taken over them.

    Args:
        line (Operation): A fit line of this release.
        recorded (JsonValue): The parameters the line is to hold.

    Returns:
        Operation: The line as a release that recorded those parameters wrote it.
    """
    step = Fit.model_validate_json(line.parameters_json)
    full = canonical_json(step.model_dump(mode="json"))
    parameters = canonical_json(recorded)
    preimage = plan_preimage(step)
    assert preimage.endswith(full)
    other = preimage[: len(preimage) - len(full)] + parameters
    return line.model_copy(
        update={
            "parameters_json": parameters.decode(),
            "plan_hash": "sha256:" + hashlib.sha256(other).hexdigest(),
        }
    )


def _without_the_iteration_limit(line: Operation) -> Operation:
    """Rewrite a fit line as a release without that defaulted settings field recorded it.

    Returns:
        Operation: The line as the older release wrote it.
    """
    recorded = json.loads(line.parameters_json)
    del recorded["settings"]["iteration_limit"]
    return _with_recorded_parameters(line, recorded)


def _with_the_iteration_limit_as_text(line: Operation) -> Operation:
    """Rewrite a fit line so that one recorded value reads as another one in this release.

    Returns:
        Operation: The line with the limit as text, which this release reads as a number.
    """
    recorded = json.loads(line.parameters_json)
    recorded["settings"]["iteration_limit"] = str(recorded["settings"]["iteration_limit"])
    return _with_recorded_parameters(line, recorded)


def test_a_fit_recorded_before_a_defaulted_field_existed_commits_in_a_fresh_session(
    root: Path,
) -> None:
    first, today = _fitted(root)
    older = _without_the_iteration_limit(first.operations.entries()[1])
    recorded = json.loads(older.parameters_json)
    step = Fit.model_validate_json(older.parameters_json).as_recorded(recorded)
    assert step is not None
    _, output = first.workspace.run(step)
    target = content_hash(document_of(output))
    assert target != today
    _planted(first, older.model_copy(update={"operation_id": 3, "result_ids": (target,)}))
    fresh = sf.open_project(root)
    sf.commit(target=target, project=fresh)
    assert [entry.status for entry in fresh.runs.entries()] == ["stored"]
    assert fresh.store.contains(target)


def test_a_line_without_a_defaulted_field_does_not_make_the_result_that_names_the_field(
    root: Path,
) -> None:
    first, target = _fitted(root)
    read, fit = first.operations.entries()
    older = _without_the_iteration_limit(fit)
    assert Fit.model_validate_json(older.parameters_json) == Fit.model_validate_json(
        fit.parameters_json
    )
    first.operations.path.write_text(
        read.model_dump_json() + "\n" + older.model_dump_json() + "\n", encoding="utf-8"
    )
    fresh = sf.open_project(root)
    with pytest.raises(LineageError, match=r"line 2 \(fit\): id differs") as refused:
        sf.commit(target=target, project=fresh)
    assert [(line.operation_id, line.reason) for line in refused.value.skipped] == [
        (2, "id_differs")
    ]
    assert fresh.runs.entries() == ()


def test_a_line_whose_value_reads_as_another_one_is_skipped_as_a_plan_hash_mismatch(
    root: Path,
) -> None:
    first, target = _fitted(root)
    read, fit = first.operations.entries()
    older = _with_the_iteration_limit_as_text(fit)
    assert Fit.model_validate_json(older.parameters_json) == Fit.model_validate_json(
        fit.parameters_json
    )
    first.operations.path.write_text(
        read.model_dump_json() + "\n" + older.model_dump_json() + "\n", encoding="utf-8"
    )
    fresh = sf.open_project(root)
    with pytest.raises(LineageError, match=r"line 2 \(fit\): plan hash differs") as refused:
        sf.commit(target=target, project=fresh)
    assert "a parameter or a default changed since the line was written" in str(refused.value)
    assert "numerics epoch" not in str(refused.value)
    assert [(line.operation_id, line.reason) for line in refused.value.skipped] == [
        (2, "plan_hash_differs")
    ]
    assert fresh.runs.entries() == ()


def _as_hashed_under_epoch(line: Operation, epoch: int) -> Operation:
    """Rewrite a line's plan hash as a release with another numerics epoch computed it.

    The parameters stay exactly as recorded; only the epoch line of the preimage changes, as a
    release with that epoch wrote it. The code under test runs unpatched.

    Returns:
        Operation: The line with the plan hash of the other epoch.
    """
    step = Fit.model_validate_json(line.parameters_json)
    preimage = plan_preimage(step)
    current = b"\n" + str(NUMERICS_EPOCH).encode() + b"\n"
    assert preimage.count(current) == 1
    other = preimage.replace(current, b"\n" + str(epoch).encode() + b"\n")
    return line.model_copy(update={"plan_hash": "sha256:" + hashlib.sha256(other).hexdigest()})


def test_a_line_hashed_under_another_numerics_epoch_names_the_epoch_not_a_parameter(
    root: Path,
) -> None:
    first, target = _fitted(root)
    read, fit = first.operations.entries()
    older = _as_hashed_under_epoch(fit, NUMERICS_EPOCH - 1)
    assert older.parameters_json == fit.parameters_json
    first.operations.path.write_text(
        read.model_dump_json() + "\n" + older.model_dump_json() + "\n", encoding="utf-8"
    )
    fresh = sf.open_project(root)
    with pytest.raises(LineageError, match=r"line 2 \(fit\): plan hash differs") as refused:
        sf.commit(target=target, project=fresh)
    message = str(refused.value)
    assert "the recorded parameters are unchanged" in message
    assert "the numerics epoch changed since the line was written" in message
    assert "a parameter or a default changed" not in message
    assert [(line.operation_id, line.reason) for line in refused.value.skipped] == [
        (2, "plan_hash_head")
    ]
    assert fresh.runs.entries() == ()


def test_an_altered_plan_hash_is_not_claimed_as_an_epoch_change_alone(root: Path) -> None:
    first, target = _fitted(root)
    read, fit = first.operations.entries()
    digits = fit.plan_hash.removeprefix("sha256:")
    flipped = ("0" if digits[0] != "0" else "1") + digits[1:]
    altered = fit.model_copy(update={"plan_hash": "sha256:" + flipped})
    first.operations.path.write_text(
        read.model_dump_json() + "\n" + altered.model_dump_json() + "\n", encoding="utf-8"
    )
    fresh = sf.open_project(root)
    with pytest.raises(LineageError, match=r"line 2 \(fit\): plan hash differs") as refused:
        sf.commit(target=target, project=fresh)
    message = str(refused.value)
    assert "or the line was altered" in message
    assert "a parameter or a default changed" not in message
    assert [(line.operation_id, line.reason) for line in refused.value.skipped] == [
        (2, "plan_hash_head")
    ]
    assert fresh.runs.entries() == ()


_LOGGING_SF: Final = (
    "import logging, sys; from spectrafit.cli import main; "
    "logging.basicConfig(level=logging.INFO); sys.exit(main(sys.argv[1:]))"
)
"""The ``sf`` command line with INFO logging on standard error, as a caller may configure it."""

_MODULE_SF: Final = ("-m", "spectrafit")
"""``python -m spectrafit``: the command line as a user runs it, logging silent."""


def _sf(
    root: Path, seed: str, *arguments: str, entry: tuple[str, ...] = _MODULE_SF
) -> subprocess.CompletedProcess[str]:
    """Run the ``sf`` command line in its own OS process with its own hash seed.

    By default as ``python -m spectrafit``; with ``entry=("-c", _LOGGING_SF)`` the process
    logs at INFO on standard error, so a test can see which path a commit took.

    Returns:
        subprocess.CompletedProcess[str]: The finished process.
    """
    env = {key: value for key, value in os.environ.items() if key != PROJECT_ENV}
    env["PYTHONHASHSEED"] = seed
    return subprocess.run(  # noqa: S603  the test's own interpreter on its own package
        [sys.executable, *entry, *arguments, "--project", str(root)],
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )


def test_a_fit_and_its_commit_in_two_os_processes_store_the_run(root: Path) -> None:
    options = OPTIONS.model_dump_json()
    read = _sf(
        root, "1", "read", "read", "--path", "spectrum.csv", "--options", options, "--yes", "--json"
    )
    assert read.returncode == codes.OK, read.stderr
    (source,) = json.loads(read.stdout)["planned"]["documents"]
    model = MODEL.model_dump_json()
    fit = _sf(root, "2", "fit", "fit", "--source", source, "--model", model, "--yes", "--json")
    assert fit.returncode == codes.OK, fit.stderr
    target = str(json.loads(fit.stdout)["result_id"])
    between = sf.open_project(root)
    assert not between.store.contains(target)
    assert between.runs.entries() == ()
    logging_entry = ("-c", _LOGGING_SF)
    commit = _sf(
        root, "3", "project", "commit", "--target", target, "--yes", "--json", entry=logging_entry
    )
    assert commit.returncode == codes.OK, commit.stderr
    assert json.loads(commit.stdout)["status"] == "committed"
    rebuilt = f"commit of {target}: rebuilt by re-running line 2 (fit)"
    assert commit.stderr.count(rebuilt) == 2  # the dry run, then the commit
    session = sf.open_project(root)
    assert session.store.contains(target)
    assert [entry.status for entry in session.runs.entries()] == ["stored"]
    assert [op.kind for op in session.operations.entries()] == ["read", "fit", "commit"]


def test_a_wrong_id_in_a_log_before_result_ids_re_runs_each_distinct_fit_once(
    root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    first, _ = _fitted(root)
    for start in range(1, FITS):
        peak = PEAK.model_copy(update={"amplitude": ParameterSpec(value=4.0 + start)})
        _fit_again(first, FitModel(components=(peak, LINE)))
    entries = first.operations.entries()
    again = entries[-1].model_copy(update={"operation_id": len(entries) + 1})
    report = operation_of(
        ExpressionCheckStep(expression="a*x + b"), operation_id=len(entries) + 2, origin="human"
    )
    _planted(first, again, report)
    _as_written_before_result_ids(first)
    kinds, models = _counted_re_runs(monkeypatch)
    capsys.readouterr()
    commit = ("project", "commit", "--project", str(root), "--target", NO_SUCH_RESULT)
    assert run_cli(app, [*commit, "--dry-run", "--json"]) == codes.DATA
    refused = capsys.readouterr().err
    assert kinds == ["fit"] * FITS
    assert len(models) == FITS
    assert "line 5 (fit): same step as line 6" in refused
    assert "lines never re-run: 2 (expression_check, read)" in refused
    with pytest.raises(LineageError, match=r"line 5 \(fit\): same step as line 6") as raised:
        sf.commit(target=NO_SUCH_RESULT, project=sf.open_project(root))
    assert [(line.operation_id, line.reason) for line in raised.value.skipped] == [
        (7, "makes_no_document"),
        (6, "id_differs"),
        (5, "same_step"),
        (4, "id_differs"),
        (3, "id_differs"),
        (2, "id_differs"),
        (1, "not_an_operation"),
    ]


def test_a_refusal_keeps_the_reason_of_a_fit_line_behind_many_reads(root: Path) -> None:
    first, target = _fitted(root)
    read, fit = first.operations.entries()
    older = _with_the_iteration_limit_as_text(fit)
    reads = [read.model_copy(update={"operation_id": number}) for number in range(3, 30)]
    lines = [read, older, *reads]
    first.operations.path.write_text(
        "".join(_before_result_ids(line) + "\n" for line in lines), encoding="utf-8"
    )
    with pytest.raises(LineageError) as refused:
        sf.commit(target=target, project=sf.open_project(root))
    assert "line 2 (fit): plan hash differs" in str(refused.value)
    assert "lines never re-run: 28 (read)" in str(refused.value)
    reasons = [(line.operation_id, line.reason) for line in refused.value.skipped]
    reads = [(number, "not_an_operation") for number in range(29, 2, -1)]
    assert reasons == [*reads, (2, "plan_hash_differs"), (1, "not_an_operation")]


def test_a_refusal_names_the_newest_skips_and_counts_the_older_ones(root: Path) -> None:
    first, _ = _fitted(root)
    fit = first.operations.entries()[1]
    unknown = [
        fit.model_copy(update={"operation_id": number, "kind": "no_such_step"})
        for number in range(3, 30)
    ]
    _planted(first, *unknown)
    _as_written_before_result_ids(first)
    with pytest.raises(LineageError) as refused:
        sf.commit(target=NO_SUCH_RESULT, project=sf.open_project(root))
    text = str(refused.value)
    assert "line 29 (no_such_step): unknown kind" in text
    assert "line 10 (no_such_step)" in text
    assert "line 9 (no_such_step)" not in text
    assert "8 older lines skipped too, see the log" in text
    reasons = [(line.operation_id, line.reason) for line in refused.value.skipped]
    unknown_lines = [(number, "unknown_kind") for number in range(29, 2, -1)]
    assert reasons == [*unknown_lines, (2, "id_differs"), (1, "not_an_operation")]


def test_a_commit_in_a_project_with_an_empty_log_is_refused(root: Path) -> None:
    with pytest.raises(
        LineageError, match=r"no recorded step made .*the operation log records no step"
    ):
        sf.commit(target=NO_SUCH_RESULT, project=sf.open_project(root))


def _counted_re_runs(monkeypatch: pytest.MonkeyPatch) -> tuple[list[str], list[FitModel]]:
    """Count every step the commit re-runs and every fit the solver runs from now on.

    Returns:
        tuple[list[str], list[FitModel]]: The kinds the commit re-ran and the models fitted,
            filled as the calls happen.
    """
    kinds: list[str] = []
    models: list[FitModel] = []
    real_run = commit_step.run_step

    def recording[O: BaseModel](
        step: Step, output: type[O], fetch: FetchDocument | None, *, door: Door = "library"
    ) -> O:
        kinds.append(step.kind)
        return real_run(step, output, fetch, door=door)

    def counting(signal: Signal, model: FitModel, settings: FitSettings) -> FitResult:
        models.append(model)
        return fit_signal(signal, model, settings)

    monkeypatch.setattr(commit_step, "run_step", recording)
    monkeypatch.setattr("spectrafit.fitting.fit_step.fit_signal", counting)
    return kinds, models


def _many_fits(root: Path) -> tuple[ProjectSession, list[str]]:
    """Fit the file `FITS` times in one session, each with another start amplitude.

    Returns:
        tuple[ProjectSession, list[str]]: The session and the result ids, oldest first.
    """
    first, target = _fitted(root)
    targets = [target]
    for start in range(1, FITS):
        peak = PEAK.model_copy(update={"amplitude": ParameterSpec(value=4.0 + start)})
        targets.append(_fit_again(first, FitModel(components=(peak, LINE))))
    assert len(set(targets)) == FITS
    return first, targets


def test_a_fit_records_its_result_id_on_its_operation(root: Path) -> None:
    session, target = _fitted(root)
    read, fit = session.operations.entries()
    assert fit.result_ids == (target,)
    assert fit.records_results
    assert read.result_ids == ()


def test_a_wrong_id_is_refused_at_once_without_a_re_run(
    root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _many_fits(root)
    kinds, models = _counted_re_runs(monkeypatch)
    capsys.readouterr()
    commit = ("project", "commit", "--project", str(root), "--target", NO_SUCH_RESULT)
    assert run_cli(app, [*commit, "--dry-run", "--json"]) == codes.DATA
    refused = capsys.readouterr().err
    assert f"no recorded step made {NO_SUCH_RESULT}" in refused
    assert (kinds, models) == ([], [])
    with pytest.raises(LineageError, match=f"no recorded step made {NO_SUCH_RESULT}"):
        sf.commit(target=NO_SUCH_RESULT, project=sf.open_project(root))
    assert (kinds, models) == ([], [])
    assert sf.open_project(root).runs.entries() == ()


@pytest.mark.parametrize("pick", range(FITS))
def test_a_log_of_many_fits_commits_the_named_one_with_one_re_run(
    root: Path, monkeypatch: pytest.MonkeyPatch, pick: int
) -> None:
    _, targets = _many_fits(root)
    plan = ProjectCommit(target=targets[pick])
    fresh = sf.open_project(root)
    kinds, models = _counted_re_runs(monkeypatch)
    planned = plan.run(fresh.fetch)
    assert planned.rebuilt
    assert planned.documents[-1] == targets[pick]
    assert kinds == ["fit"]
    assert len(models) == 1
    committed = sf.commit(target=targets[pick], project=sf.open_project(root))
    assert committed.rebuilt
    assert kinds == ["fit", "fit"]
    assert [entry.status for entry in fresh.runs.entries()] == ["stored"]


def test_a_recorded_line_that_re_runs_to_another_id_is_refused_after_one_re_run(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, targets = _many_fits(root)
    kinds, _ = _counted_re_runs(monkeypatch)

    def stopped_early(signal: Signal, model: FitModel, _settings: FitSettings) -> FitResult:
        return fit_signal(signal, model, TrfSettings(iteration_limit=1))

    monkeypatch.setattr("spectrafit.fitting.fit_step.fit_signal", stopped_early)
    with pytest.raises(
        LineageError, match=r"no recorded step re-runs to .*line 2 \(fit\): id"
    ) as refused:
        sf.commit(target=targets[0], project=sf.open_project(root))
    assert kinds == ["fit"]
    assert [(line.operation_id, line.reason) for line in refused.value.skipped] == [
        (2, "id_differs")
    ]


def test_a_log_before_result_ids_still_commits_by_the_walk(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first, targets = _many_fits(root)
    _as_written_before_result_ids(first)
    kinds, _ = _counted_re_runs(monkeypatch)
    committed = sf.commit(target=targets[0], project=sf.open_project(root))
    assert committed.rebuilt
    assert kinds == ["fit"] * FITS
    assert sf.open_project(root).store.contains(targets[0])


def test_a_mixed_log_walks_only_the_lines_without_result_ids(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first, old_target = _fitted(root)
    _as_written_before_result_ids(first)
    session = sf.open_project(root)
    new_targets = [
        _fit_again(
            session,
            FitModel(
                components=(
                    PEAK.model_copy(update={"amplitude": ParameterSpec(value=4.0 + start)}),
                    LINE,
                )
            ),
        )
        for start in range(1, FITS)
    ]
    assert [line.records_results for line in session.operations.entries()] == [
        False,
        False,
        *[True] * (FITS - 1),
    ]
    kinds, _ = _counted_re_runs(monkeypatch)
    committed = sf.commit(target=old_target, project=sf.open_project(root))
    assert committed.rebuilt
    assert kinds == ["fit"]
    with pytest.raises(LineageError, match=r"no recorded step made .*line 2 \(fit\): id differs"):
        sf.commit(target=NO_SUCH_RESULT, project=sf.open_project(root))
    assert kinds == ["fit", "fit"]
    newest = sf.commit(target=new_targets[-1], project=sf.open_project(root))
    assert newest.rebuilt
    assert kinds == ["fit", "fit", "fit"]


def _read_under_the_next_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run this process as the release that bumps `ModelledResult` to the next MODEL.

    The type's MODEL goes up by one, its stored bodies migrate unchanged from the MODEL before,
    and the fresh replay runs in this process, so it runs the bumped release too.
    """
    stored = ModelledResult.SCHEMA_VERSION
    bumped = stored.bump("MODEL")
    monkeypatch.setattr(ModelledResult, "SCHEMA_VERSION", bumped)
    real_chain = REGISTRY.migration_chain

    def unchanged(body: dict[str, JsonValue]) -> dict[str, JsonValue]:
        return body

    def migration_chain(doc_type: str) -> MigrationChain | None:
        if doc_type == ModelledResult.DOC_TYPE:
            step = MigrationStep(source=stored, target=bumped, migrate=unchanged)
            return MigrationChain(start=stored, steps=(step,))
        return real_chain(doc_type)

    monkeypatch.setattr(REGISTRY, "migration_chain", migration_chain)
    monkeypatch.setattr("spectrafit.project.commit.replay_fresh", replay_recipe)


def test_a_result_stored_under_one_model_commits_after_a_migration_under_its_stored_id(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first, target = _fitted(root)
    sf.commit(target=target, project=first)
    _read_under_the_next_model(monkeypatch)
    fresh = sf.open_project(root)
    migrated = fresh.store.get_any(target, REGISTRY)
    assert migrated.content_id == target
    assert content_hash(migrated.document) != target
    committed = sf.commit(target=target, project=fresh)
    assert committed.target == target
    assert not committed.rebuilt
    assert committed.documents[-1] == content_hash(migrated.document)
    assert [entry.status for entry in fresh.runs.entries()] == ["stored", "stored"]
    assert fresh.store.contains(target)


def test_a_held_document_of_this_model_counts_as_migrated_only_if_a_step_ran(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A same-MODEL step that changes the body keeps the stored id."""
    first, target = _fitted(root)
    sf.commit(target=target, project=first)
    stored = ModelledResult.SCHEMA_VERSION
    bumped = stored.bump("ADDITION")
    real_chain = REGISTRY.migration_chain

    def without_uncertainty(body: dict[str, JsonValue]) -> dict[str, JsonValue]:
        return {name: value for name, value in body.items() if name != "uncertainty"}

    def migration_chain(doc_type: str) -> MigrationChain | None:
        if doc_type == ModelledResult.DOC_TYPE:
            step = MigrationStep(source=stored, target=bumped, migrate=without_uncertainty)
            return MigrationChain(start=stored, steps=(step,))
        return real_chain(doc_type)

    monkeypatch.setattr(ModelledResult, "SCHEMA_VERSION", bumped)
    monkeypatch.setattr(REGISTRY, "migration_chain", migration_chain)
    fresh = sf.open_project(root)
    read = fresh.store.get_any(target, REGISTRY)
    assert read.migrated
    assert read.stored_version.model == bumped.model
    assert content_hash(read.document) != target
    held = find_candidate(fresh, target, door="library")
    assert held.content_id == target
    assert held.document == read.document
    assert not held.rebuilt
