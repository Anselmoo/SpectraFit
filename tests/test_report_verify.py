"""The verification file written when a fit report is closed.

A project folder holds a data file, an object store and a plan store. The raw signal read from
the file is regridded, the regridded signal is committed (`commit_result`, a fresh-process
replay), fitted, and the fit's `ModelledResult` is stored. `close_report` then writes the
verification script (and on request the notebook), runs it in a fresh process and keeps it
only if the recomputed ResultDigest matches. Every refusal and every failing run is planted:
an uncommitted result, a fit result that does not belong to the stored one, a stored result
that does not replay, a swapped input file and an edited verification file.
"""

import ast
import asyncio
import functools
import hashlib
import json
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import assert_type

import numpy as np
import pytest
from fastmcp import Client
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from pydantic import BaseModel, ConfigDict, JsonValue, ValidationError
from tests.agent_proposals import committed, file_tool_proposal
from tests.longhand_project import OPTIONS as LONGHAND_OPTIONS
from tests.longhand_project import Project as LonghandProject
from tests.longhand_project import make_project

from spectrafit.cli import app, run_cli
from spectrafit.fitting import (
    FitRequest,
    FitResult,
    fit_data_from_signal,
    fit_spectrum,
    modelled_result,
)
from spectrafit.fitting.fit_step import with_profile
from spectrafit.mcp import build_server
from spectrafit.model.background import DeclaredSubtraction
from spectrafit.model.components import (
    FitModel,
    GaussianPeak,
    LinearBackground,
    ParameterSpec,
    qualified,
)
from spectrafit.prep.interpolation import UniformAxis
from spectrafit.prep.regrid import Regrid
from spectrafit.project import paths as paths_module
from spectrafit.project.approval import ApprovalGate, HumanApproval
from spectrafit.project.commit import commit_result
from spectrafit.project.hashing import NUMERICS_EPOCH, content_hash
from spectrafit.project.identities import new_run_id, result_digest
from spectrafit.project.ledger import RunEntry, RunFlag, RunLedger
from spectrafit.project.operation_log import OPERATION_LOG_FORMAT
from spectrafit.project.operations import commit_step, plan_step_writes, run_view_step
from spectrafit.project.paths import (
    CopyOffer,
    InsideProject,
    OutsideProject,
    ProjectRoot,
    undo_created,
)
from spectrafit.project.platform import platform_class
from spectrafit.project.recipe import PlanStore, Workspace, document_of
from spectrafit.project.session import PROJECT_ENV, init_project, open_project
from spectrafit.project.store import ObjectStore
from spectrafit.project.tiers import ModelledResult, OperationRef, PreparedSignal, RawSignal
from spectrafit.reading import ColumnsOptions, read_columns
from spectrafit.report import close_report as exported_close_report
from spectrafit.report import verify as verify_module
from spectrafit.report.close_step import CloseReport
from spectrafit.report.verify import (
    EXIT_DIGEST_DIFFERS,
    EXIT_EPOCH_DIFFERS,
    EXIT_ERROR,
    EXIT_INPUT_CHANGED,
    EXIT_LINEAGE_DIFFERS,
    EXIT_NOT_COMPARABLE,
    EXIT_NOT_FOUND,
    EXIT_SAME_WITHIN_TOLERANCE,
    EXIT_UNEXPECTED,
    EXIT_VERIFIED,
    ClosedReport,
    ColumnsSource,
    FileForm,
    InsideLocator,
    OutsideLocator,
    VerificationPlan,
    VerificationRefusedError,
    close_report,
    locator_of,
    resolve_locator,
    verify_notebook,
    verify_plan,
    verify_text,
)
from spectrafit.steps.files import FileContents
from spectrafit.steps.paths import PathPolicy

OPTIONS = ColumnsOptions(axis_unit="eV", value_unit="a.u.")
MODEL = FitModel(
    components=(
        GaussianPeak(
            id="g",
            amplitude=ParameterSpec(value=1.5, min=0.0),
            center=ParameterSpec(value=7119.0),
            sigma=ParameterSpec(value=2.0, min=0.1),
        ),
        LinearBackground(
            id="bg", slope=ParameterSpec(value=0.0), intercept=ParameterSpec(value=0.0)
        ),
    )
)
SLOPE = qualified(MODEL.components[1], "slope")
OPERATION = OperationRef(name="fit", digest="sha256:" + "cd" * 32)


class Project(BaseModel):
    """A project folder with a committed fit, as the tests build it.

    Attributes:
        root (Path): The project folder.
        workspace (Workspace): Store and plan store inside the folder.
        result (FitResult): The fit.
        stored (ModelledResult): Its stored document.
        source (ColumnsSource): How the data file is read.
        ledger (RunLedger): The run ledger the fitted signal was committed to.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    root: Path
    workspace: Workspace
    result: FitResult
    stored: ModelledResult
    source: ColumnsSource
    ledger: RunLedger


def _table(seed: int = 20261123) -> bytes:
    rng = np.random.default_rng(seed)
    axis = np.linspace(7100.0, 7140.0, 161)
    values = 2.0 * np.exp(-0.5 * ((axis - 7120.0) / 2.5) ** 2) + 0.01 * (axis - 7100.0)
    values = values + rng.normal(0.0, 0.02, axis.size)
    lines = [f"{a!r} {v!r}" for a, v in zip(axis.tolist(), values.tolist(), strict=True)]
    return ("\n".join(lines) + "\n").encode("ascii")


def _commit_fit(root: Path, data_file: Path, source_path: str) -> Project:
    """Read, regrid, commit, fit and store; the store and plans live in the project.

    Returns:
        Project: The project with its committed fit.
    """
    init_project(root)
    store = ObjectStore(root=root / ".spectrafit" / "store")
    workspace = Workspace(store=store, plans=PlanStore(root=store.root))
    raw = read_columns(data_file.read_bytes(), path=source_path, options=OPTIONS).signals[0]
    store.put(raw)
    workspace = workspace.with_document(raw)
    step = Regrid(
        source=content_hash(raw),
        method="linear",
        target=UniformAxis(start=7105.0, stop=7135.0, step=0.25),
    )
    workspace, output = workspace.run(step)
    signal = document_of(output)
    assert isinstance(signal, PreparedSignal)
    ledger = RunLedger(path=root / ".spectrafit" / "runs.jsonl")
    entry = commit_result(signal, workspace, ledger)
    assert entry.stored
    result = fit_spectrum(FitRequest(model=MODEL, data=fit_data_from_signal(signal)))
    stored = modelled_result(
        result,
        parents=(content_hash(signal),),
        operation=OPERATION,
        parent_conditions=(signal.conditions,),
    )
    store.put(stored)
    return Project(
        root=root,
        workspace=workspace,
        result=result,
        stored=stored,
        source=ColumnsSource(file=data_file, options=OPTIONS),
        ledger=ledger,
    )


@functools.cache
def _template(base: Path) -> Project:
    """Build the project with the data file inside once per process.

    Args:
        base (Path): The folder that holds the temporary folder of every test.

    Returns:
        Project: The template, only read; `_inside_project` gives a test its copy.
    """
    root = base / "report-verify-template" / "project"
    (root / "data").mkdir(parents=True)
    data_file = root / "data" / "fe_k.dat"
    data_file.write_bytes(_table())
    return _commit_fit(root, data_file, "data/fe_k.dat")


@pytest.fixture(scope="module", autouse=True)
def _template_is_built_before_any_patch(tmp_path_factory: pytest.TempPathFactory) -> None:
    _template(tmp_path_factory.getbasetemp())


def _inside_project(tmp_path: Path) -> Project:
    """Copy the committed project into the test's folder, in every path it holds.

    Building it replays the commit in a fresh process, about a second; most tests only need a
    project of their own to write into or to damage.

    Args:
        tmp_path (Path): The test's folder.

    Returns:
        Project: The copy; its frozen documents and steps are those of the template.
    """
    return _copied(_template(tmp_path.parent), tmp_path / "project")


def _copied(template: Project, root: Path) -> Project:
    """Copy a project and name the copy in every path it holds.

    Args:
        template (Project): The project; it is only read.
        root (Path): The folder of the copy; it must not exist. A data file outside the project
            lies as far from this folder as the one of the template does from the template.

    Returns:
        Project: The copy.
    """
    shutil.copytree(template.root, root)
    data_file = root.parent / template.source.file.relative_to(template.root.parent)
    if not data_file.exists():
        data_file.parent.mkdir()
        shutil.copy2(template.source.file, data_file)
    assert template.workspace.store is not None
    store = ObjectStore(root=root / template.workspace.store.root.relative_to(template.root))
    return template.model_copy(
        update={
            "root": root,
            "workspace": template.workspace.model_copy(
                update={"store": store, "plans": PlanStore(root=store.root)}
            ),
            "source": template.source.model_copy(update={"file": data_file}),
            "ledger": RunLedger(path=root / template.ledger.path.relative_to(template.root)),
        }
    )


@functools.lru_cache(maxsize=8)
def _closed_template(base: Path, name: str | None, *, both: bool) -> tuple[Project, ClosedReport]:
    """Close the report of a copy of `_template` once per process, name and choice of forms.

    Args:
        base (Path): The folder that holds the temporary folder of every test.
        name (str | None): The file stem, as `close_report` takes it.
        both (bool): Write the notebook too.

    Returns:
        tuple[Project, ClosedReport]: The closed project, only read, and what closing it gave.
    """
    folder = base / f"report-verify-closed-{name}-{'both' if both else 'script'}"
    folder.mkdir()
    project = _copied(_template(base), folder / "project")
    return project, _close(project, name=name, both=both)


def _closed_project(
    tmp_path: Path, *, name: str | None = "fit", both: bool = False
) -> tuple[Project, ClosedReport]:
    """Copy a project whose report is closed already, for a test of what is done with the files.

    Closing runs each written file in a fresh process. A closed project may be moved
    (`test_moving_the_project_folder_keeps_the_file_runnable`), so the copy verifies as well. A
    test of the closing itself closes its own `_inside_project`.

    Args:
        tmp_path (Path): The test's folder.
        name (str | None): The file stem.
        both (bool): With the notebook.

    Returns:
        tuple[Project, ClosedReport]: The copy and what closing gave; it holds no absolute path.
    """
    template, closed = _closed_template(tmp_path.parent, name, both=both)
    return _copied(template, tmp_path / "project"), closed


def _renamed_input(tmp_path: Path, name: str) -> Project:
    """Give a copy of the committed project whose data file has another name on disk.

    Args:
        tmp_path (Path): The test's folder.
        name (str): The new name; the stored signal keeps the path it was read under.

    Returns:
        Project: The copy.
    """
    project = _inside_project(tmp_path)
    data_file = project.source.file.rename(project.source.file.with_name(name))
    return project.model_copy(
        update={"source": project.source.model_copy(update={"file": data_file})}
    )


def _without_result(tmp_path: Path) -> Project:
    """Give a copy of the committed project whose store does not hold the fit result.

    Args:
        tmp_path (Path): The test's folder.

    Returns:
        Project: The copy; its signal is committed.
    """
    project = _inside_project(tmp_path)
    store = project.workspace.store
    assert store is not None
    store.object_path(content_hash(project.stored)).unlink()
    return project


def test_a_copy_of_the_project_names_no_path_of_the_template(tmp_path: Path) -> None:
    """A test that damages its project leaves the project of every other test as it was."""
    template, project = _template(tmp_path.parent), _inside_project(tmp_path)
    assert str(template.root) in template.model_dump_json()
    assert str(template.root) not in project.model_dump_json()
    files = {path: path.read_bytes() for path in template.root.rglob("*") if path.is_file()}
    project.source.file.write_bytes(b"")
    project.ledger.path.write_bytes(b"")
    shutil.rmtree(project.root / ".spectrafit" / "store")
    kept = {path: path.read_bytes() for path in template.root.rglob("*") if path.is_file()}
    assert kept == files
    assert b"" not in {files[template.source.file], files[template.ledger.path]}


def _run(path: Path, *, isolated: bool = True) -> subprocess.CompletedProcess[str]:
    flags = ["-I"] if isolated else []
    return subprocess.run(  # noqa: S603  the test's own interpreter on a file it just wrote
        [sys.executable, *flags, str(path)], capture_output=True, text=True, check=False
    )


def _close(
    project: Project, *, name: str | None = "fit", copy_outside: bool = False, both: bool = False
) -> ClosedReport:
    forms: frozenset[FileForm] = frozenset({"script", "notebook"} if both else {"script"})
    return close_report(
        project.result,
        project.stored,
        project=ProjectRoot(root=project.root),
        workspace=project.workspace,
        ledger=project.ledger,
        sources=(project.source,),
        name=name,
        copy_outside=copy_outside,
        forms=forms,
    )


def _run_code(code: str, cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603  the test's own interpreter, the notebook's own code
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, check=False, cwd=cwd
    )


class _Cell(BaseModel):
    """A notebook cell as far as the test reads it."""

    cell_type: str
    source: str | tuple[str, ...]


class _Notebook(BaseModel):
    """A notebook as far as the test reads it."""

    cells: tuple[_Cell, ...]
    nbformat: int


def _notebook_code(path: Path) -> str:
    notebook = _Notebook.model_validate_json(path.read_bytes())
    assert notebook.nbformat == 4
    return "\n".join("".join(cell.source) for cell in notebook.cells if cell.cell_type == "code")


def _plan_of(script: Path) -> VerificationPlan:
    tree = ast.parse(script.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "PLAN" for target in node.targets
        ):
            assert isinstance(node.value, ast.Constant)
            assert isinstance(node.value.value, str)
            return VerificationPlan.model_validate_json(node.value.value)
    pytest.fail("the script has no PLAN")


def _replace_plan(script: Path, plan: VerificationPlan) -> None:
    text = script.read_text(encoding="utf-8")
    old = _plan_of(script)
    new_text = text.replace(ascii(old.model_dump_json()), ascii(plan.model_dump_json()))
    assert new_text != text
    script.write_text(new_text, encoding="utf-8")


def test_closing_a_committed_fit_writes_a_script_that_verifies_in_a_fresh_process(
    tmp_path: Path,
) -> None:
    project = _inside_project(tmp_path)
    closed = close_report(
        project.result,
        project.stored,
        project=ProjectRoot(root=project.root),
        workspace=project.workspace,
        ledger=project.ledger,
        sources=(project.source,),
    )
    assert [written.form for written in closed.files] == ["script"]
    script = project.root / closed.files[0].relative
    assert script.parent == project.root / "verification"
    assert closed.expected == result_digest(project.stored)
    assert closed.outside == ()
    finished = _run(script)
    assert finished.returncode == EXIT_VERIFIED, finished.stderr
    assert closed.expected in finished.stderr
    assert script.read_text(encoding="ascii").isascii()


@pytest.mark.structural
def test_the_plan_of_a_csv_read_without_table_options_records_the_resolved_table(
    tmp_path: Path,
) -> None:
    """The plan holds the table the read used, never the default ``"auto"``."""
    root = tmp_path / "project"
    (root / "data").mkdir(parents=True)
    data_file = root / "data" / "fe_k.csv"
    data_file.write_bytes(b"energy_eV,intensity\n" + _table().replace(b" ", b","))
    project = _commit_fit(root, data_file, "data/fe_k.csv")
    closed = _close(project)
    script = project.root / closed.files[0].relative
    table = _plan_of(script).inputs[0].options.table
    assert (table.delimiter, table.header_rows) == (",", 1)
    finished = _run(script)
    assert finished.returncode == EXIT_VERIFIED, finished.stderr


def test_an_edited_expected_digest_or_model_makes_the_file_fail(tmp_path: Path) -> None:
    project, closed = _closed_project(tmp_path, name=None)
    script = project.root / closed.files[0].relative
    plan = _plan_of(script)
    _replace_plan(script, plan.model_copy(update={"expected": "sha256:" + "0" * 64}))
    finished = _run(script)
    assert finished.returncode == EXIT_DIGEST_DIFFERS
    assert "ResultDigest" in finished.stderr
    _replace_plan(script, plan)
    assert _run(script).returncode == EXIT_VERIFIED
    peak = plan.model.components[0]
    assert isinstance(peak, GaussianPeak)
    moved_start = peak.model_copy(update={"sigma": ParameterSpec(value=2.0, min=1.9, max=2.1)})
    edited = plan.model.model_copy(update={"components": (moved_start, plan.model.components[1])})
    _replace_plan(script, plan.model_copy(update={"model": edited}))
    assert _run(script).returncode == EXIT_DIGEST_DIFFERS


def test_a_stored_result_that_does_not_replay_is_refused_and_no_file_is_left(
    tmp_path: Path,
) -> None:
    project = _without_result(tmp_path)
    outcome = project.result.outcome
    shifted = tuple(
        parameter.model_copy(update={"value": parameter.value + 1e-9})
        for parameter in outcome.parameters
    )
    forged = project.result.model_copy(
        update={"outcome": outcome.model_copy(update={"parameters": shifted})}
    )
    stored = modelled_result(
        forged, parents=project.stored.parents, operation=OPERATION, parent_conditions=((),)
    )
    assert project.workspace.store is not None
    project.workspace.store.put(stored)
    with pytest.raises(VerificationRefusedError, match="did not verify"):
        close_report(
            forged,
            stored,
            project=ProjectRoot(root=project.root),
            workspace=project.workspace,
            ledger=project.ledger,
            sources=(project.source,),
        )
    assert not (project.root / "verification").exists()


def test_an_uncommitted_result_is_refused(tmp_path: Path) -> None:
    project = _without_result(tmp_path)
    with pytest.raises(VerificationRefusedError, match="not stored"):
        close_report(
            project.result,
            project.stored,
            project=ProjectRoot(root=project.root),
            workspace=project.workspace,
            ledger=project.ledger,
            sources=(project.source,),
        )
    assert not (project.root / "verification").exists()


def test_a_fit_result_that_is_not_the_stored_one_is_refused(tmp_path: Path) -> None:
    project = _inside_project(tmp_path)
    other = fit_spectrum(
        FitRequest(
            model=MODEL.model_copy(update={"components": MODEL.components[:1]}),
            data=project.result.request.data,
        )
    )
    with pytest.raises(VerificationRefusedError, match="stored result"):
        close_report(
            other,
            project.stored,
            project=ProjectRoot(root=project.root),
            workspace=project.workspace,
            ledger=project.ledger,
            sources=(project.source,),
        )


def _profiled(project: Project, names: tuple[str, ...]) -> Project:
    stored = with_profile(project.stored, project.result, names)
    store = project.workspace.store
    assert store is not None
    store.put(stored)
    return project.model_copy(update={"stored": stored})


@pytest.mark.structural
def test_a_report_on_a_fit_with_a_profile_closes_and_verifies_in_a_fresh_process(
    tmp_path: Path,
) -> None:
    project = _profiled(_inside_project(tmp_path), (SLOPE,))
    closed = _close(project)
    script = project.root / closed.files[0].relative
    plan = _plan_of(script)
    assert plan.profile == (SLOPE,)
    assert closed.expected == result_digest(project.stored)
    finished = _run(script)
    assert finished.returncode == EXIT_VERIFIED, finished.stderr
    # The profile is part of what is verified: a plan that names another parameter fails.
    other = plan.model_copy(update={"profile": (qualified(MODEL.components[1], "intercept"),)})
    assert verify_plan(other, script.parent).exit_code == EXIT_DIGEST_DIFFERS


@pytest.mark.structural
def test_a_fit_without_a_profile_does_not_close_the_report_of_one_with_it(tmp_path: Path) -> None:
    project, closed = _closed_project(tmp_path)
    plan = _plan_of(project.root / closed.files[0].relative)
    assert plan.profile is None
    assert "profile" not in json.loads(plan.model_dump_json())
    asked = plan.model_copy(update={"profile": (SLOPE,)})
    assert verify_plan(asked, project.root / "verification").exit_code == EXIT_DIGEST_DIFFERS


@pytest.mark.structural
def test_an_undeclared_plan_has_no_static_subtraction_key(tmp_path: Path) -> None:
    project, closed = _closed_project(tmp_path)
    plan = _plan_of(project.root / closed.files[0].relative)
    assert plan.static_subtraction is None
    assert "static_subtraction" not in json.loads(plan.model_dump_json())


def test_a_fit_that_declares_what_its_stored_signal_does_not_is_refused(tmp_path: Path) -> None:
    """The declaration belongs to the fitted signal's lineage, not to a hand-built request.

    A request whose data declare a static subtraction that the stored signal does not is not
    the fit of that signal: its result would carry another copy, so the close refuses it
    instead of writing a plan with a flag the stored result never had.
    """
    project = _inside_project(tmp_path)
    data = project.result.request.data.model_copy(
        update={
            "static_subtraction": DeclaredSubtraction(
                method="tougaard", program="QUASES", version="7.0"
            )
        }
    )
    request = project.result.request.model_copy(update={"data": data})
    declared = fit_spectrum(request)
    with pytest.raises(VerificationRefusedError, match="not the one the stored result"):
        close_report(
            declared,
            project.stored,
            project=ProjectRoot(root=project.root),
            workspace=project.workspace,
            ledger=project.ledger,
            sources=(project.source,),
        )


def test_a_source_that_reads_to_no_root_is_refused(tmp_path: Path) -> None:
    project = _inside_project(tmp_path)
    stray = project.root / "data" / "other.dat"
    stray.write_bytes(_table(seed=7))
    with pytest.raises(VerificationRefusedError, match="raw signal"):
        close_report(
            project.result,
            project.stored,
            project=ProjectRoot(root=project.root),
            workspace=project.workspace,
            ledger=project.ledger,
            sources=(ColumnsSource(file=stray, options=OPTIONS),),
        )


def test_both_forms_on_request_and_the_notebook_verifies_too(tmp_path: Path) -> None:
    project = _inside_project(tmp_path)
    closed = close_report(
        project.result,
        project.stored,
        project=ProjectRoot(root=project.root),
        workspace=project.workspace,
        ledger=project.ledger,
        sources=(project.source,),
        forms=frozenset({"script", "notebook"}),
        name="fe-k-fit",
    )
    assert sorted(written.relative for written in closed.files) == [
        "verification/fe-k-fit.ipynb",
        "verification/fe-k-fit.py",
    ]
    notebook = project.root / "verification" / "fe-k-fit.ipynb"
    finished = subprocess.run(  # noqa: S603  the test's own interpreter, the notebook's own code
        [sys.executable, "-I", "-c", _notebook_code(notebook)],
        capture_output=True,
        text=True,
        check=False,
        cwd=notebook.parent,
    )
    assert finished.returncode == EXIT_VERIFIED, finished.stderr


def test_an_existing_file_is_never_overwritten(tmp_path: Path) -> None:
    project = _inside_project(tmp_path)
    kept = project.root / "verification" / "same.py"
    kept.parent.mkdir()
    kept.write_text("# mine\n", encoding="ascii")
    with pytest.raises(VerificationRefusedError, match="already exists"):
        close_report(
            project.result,
            project.stored,
            project=ProjectRoot(root=project.root),
            workspace=project.workspace,
            ledger=project.ledger,
            sources=(project.source,),
            name="same",
        )
    assert kept.read_text(encoding="ascii") == "# mine\n"


def test_moving_the_project_folder_keeps_the_file_runnable(tmp_path: Path) -> None:
    """The folder the report was closed in is gone, so the file cannot lean on it.

    The report is closed here and not taken from `_closed_project`: the folder that one was closed
    in still exists, and a file that names it would run.
    """
    project = _inside_project(tmp_path)
    closed = _close(project, name=None)
    plan = _plan_of(project.root / closed.files[0].relative)
    assert plan.inputs[0].locator == InsideLocator(relative="data/fe_k.dat")
    moved = tmp_path / "elsewhere" / "renamed"
    moved.parent.mkdir()
    shutil.move(project.root, moved)
    assert not project.root.exists()
    finished = _run(moved / closed.files[0].relative)
    assert finished.returncode == EXIT_VERIFIED, finished.stderr


def test_a_swapped_input_file_is_detected_before_the_fit(tmp_path: Path) -> None:
    project, closed = _closed_project(tmp_path, name=None)
    script = project.root / closed.files[0].relative
    (project.root / "data" / "fe_k.dat").write_bytes(_table(seed=99))
    finished = _run(script)
    assert finished.returncode == EXIT_INPUT_CHANGED
    assert "data/fe_k.dat" in finished.stderr
    assert "before the fit" in finished.stderr


def test_the_hash_check_runs_before_any_read_or_fit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project, closed = _closed_project(tmp_path, name=None)
    plan = _plan_of(project.root / closed.files[0].relative)
    (project.root / "data" / "fe_k.dat").write_bytes(_table(seed=99))

    def refuse(*_: object, **__: object) -> None:
        pytest.fail("a fit or read ran after a hash mismatch")

    monkeypatch.setattr(verify_module, "fit_spectrum", refuse)
    monkeypatch.setattr(verify_module, "read_columns", refuse)
    outcome = verify_plan(plan, project.root / "verification")
    assert outcome.exit_code == EXIT_INPUT_CHANGED
    assert outcome.status == "input_changed"


def test_a_missing_input_file_fails_before_the_fit(tmp_path: Path) -> None:
    project, closed = _closed_project(tmp_path, name=None)
    (project.root / "data" / "fe_k.dat").unlink()
    finished = _run(project.root / closed.files[0].relative)
    assert finished.returncode == EXIT_INPUT_CHANGED
    assert "missing" in finished.stderr


@functools.lru_cache(maxsize=8)
def _outside_template(base: Path) -> Project:
    """Build the project whose data file lies beside it once per process.

    Args:
        base (Path): The folder that holds the temporary folder of every test.

    Returns:
        Project: The template, only read; `_outside_project` gives a test its copy.
    """
    folder = base / "report-verify-outside-template"
    root = folder / "project"
    root.mkdir(parents=True)
    shared = folder / "beamline"
    shared.mkdir()
    data_file = shared / "fe_k.dat"
    data_file.write_bytes(_table())
    return _commit_fit(root, data_file, "beamline/fe_k.dat")


def _outside_project(tmp_path: Path) -> Project:
    return _copied(_outside_template(tmp_path.parent), tmp_path / "project")


def test_an_outside_file_is_referenced_absolutely_with_the_warning_and_the_offer(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    project = _outside_project(tmp_path)
    with caplog.at_level(logging.WARNING, logger="spectrafit.project.paths"):
        closed = close_report(
            project.result,
            project.stored,
            project=ProjectRoot(root=project.root),
            workspace=project.workspace,
            ledger=project.ledger,
            sources=(project.source,),
        )
    assert len(closed.outside) == 1
    located = closed.outside[0]
    assert isinstance(located, OutsideProject)
    assert located.offer.target == "external/fe_k.dat"
    assert "outside the project" in caplog.text
    plan = _plan_of(project.root / closed.files[0].relative)
    locator = plan.inputs[0].locator
    assert isinstance(locator, OutsideLocator)
    assert locator.absolute == str((tmp_path / "beamline" / "fe_k.dat").resolve())
    assert plan.inputs[0].source_path == "beamline/fe_k.dat"
    moved = tmp_path / "moved"
    shutil.move(project.root, moved)
    finished = _run(moved / closed.files[0].relative)
    assert finished.returncode == EXIT_VERIFIED, finished.stderr


def test_accepting_the_copy_references_the_copy_inside_the_project(tmp_path: Path) -> None:
    project = _outside_project(tmp_path)
    closed = close_report(
        project.result,
        project.stored,
        project=ProjectRoot(root=project.root),
        workspace=project.workspace,
        ledger=project.ledger,
        sources=(project.source,),
        copy_outside=True,
    )
    assert closed.outside == ()
    plan = _plan_of(project.root / closed.files[0].relative)
    assert plan.inputs[0].locator == InsideLocator(relative="external/fe_k.dat")
    shutil.rmtree(tmp_path / "beamline")
    finished = _run(project.root / closed.files[0].relative)
    assert finished.returncode == EXIT_VERIFIED, finished.stderr


@pytest.mark.parametrize("name", ["", "../up", "a/b", "x.py", " lead", "café"])
def test_a_file_name_that_is_not_a_plain_ascii_stem_is_refused(tmp_path: Path, name: str) -> None:
    project = _inside_project(tmp_path)
    with pytest.raises(VerificationRefusedError, match="name"):
        close_report(
            project.result,
            project.stored,
            project=ProjectRoot(root=project.root),
            workspace=project.workspace,
            ledger=project.ledger,
            sources=(project.source,),
            name=name,
        )


WINDOWS_DEVICES = frozenset(
    {"con", "prn", "aux", "nul"}
    | {f"com{n}" for n in range(1, 10)}
    | {f"lpt{n}" for n in range(1, 10)}
)
"""Segments the portable path rule refuses; a project file has no such part in this property."""
SEGMENT = st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789_-", min_size=1, max_size=8).filter(
    lambda segment: segment not in WINDOWS_DEVICES
)


@settings(
    max_examples=40, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)
@given(segments=st.lists(SEGMENT, min_size=1, max_size=4), payload=st.binary(max_size=64))
def test_inside_locators_are_relative_and_resolve_under_any_project_root(
    tmp_path_factory: pytest.TempPathFactory, segments: list[str], payload: bytes
) -> None:
    """Property: an inside file gets a relative locator that resolves under a moved root."""
    base = tmp_path_factory.mktemp("prop")
    first, second = base / "one", base / "two"
    target = first.joinpath(*segments)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(payload)
    located = ProjectRoot(root=first).locate(target)
    assert isinstance(located, InsideProject)
    locator = locator_of(located)
    assert isinstance(locator, InsideLocator)
    assert not Path(locator.relative).is_absolute()
    assert resolve_locator(locator, first) == target.resolve()
    shutil.move(first, second)
    moved = resolve_locator(locator, second)
    assert hashlib.sha256(moved.read_bytes()).hexdigest() == located.sha256.removeprefix("sha256:")


def test_a_fit_of_the_raw_signal_itself_verifies(tmp_path: Path) -> None:
    root = tmp_path / "project"
    (root / "data").mkdir(parents=True)
    data_file = root / "data" / "fe_k.dat"
    data_file.write_bytes(_table())
    init_project(root)
    store = ObjectStore(root=root / ".spectrafit" / "store")
    workspace = Workspace(store=store, plans=PlanStore(root=store.root))
    raw = read_columns(data_file.read_bytes(), path="data/fe_k.dat", options=OPTIONS).signals[0]
    store.put(raw)
    result = fit_spectrum(FitRequest(model=MODEL, data=fit_data_from_signal(raw)))
    stored = modelled_result(
        result,
        parents=(content_hash(raw),),
        operation=OPERATION,
        parent_conditions=(raw.conditions,),
    )
    store.put(stored)
    closed = exported_close_report(
        result,
        stored,
        project=ProjectRoot(root=root),
        workspace=workspace,
        ledger=RunLedger(path=root / ".spectrafit" / "runs.jsonl"),
        sources=(ColumnsSource(file=data_file, options=OPTIONS),),
    )
    assert_type(closed, ClosedReport)
    script = root / closed.files[0].relative
    assert _plan_of(script).steps == ()
    assert _run(script).returncode == EXIT_VERIFIED


def test_an_edited_step_or_root_id_fails_as_a_lineage_difference(tmp_path: Path) -> None:
    project, closed = _closed_project(tmp_path, name=None)
    folder = project.root / "verification"
    plan = _plan_of(project.root / closed.files[0].relative)
    step = plan.steps[0]
    target = dict(step.parameters)
    target["target"] = {"kind": "uniform", "start": 7105.0, "stop": 7135.0, "step": 0.5}
    edited_step = step.model_copy(update={"parameters": target})
    edited = plan.model_copy(update={"steps": (edited_step,)})
    assert verify_plan(edited, folder).exit_code == EXIT_LINEAGE_DIFFERS
    entry = plan.inputs[0].model_copy(update={"content_id": "sha256:" + "1" * 64})
    assert verify_plan(plan.model_copy(update={"inputs": (entry,)}), folder).exit_code == (
        EXIT_LINEAGE_DIFFERS
    )
    assert verify_plan(plan, folder).exit_code == EXIT_VERIFIED


@pytest.mark.parametrize("text", ["", "{", '{"format": 1}', '{"format": 2}', "[]"])
def test_a_malformed_embedded_plan_is_an_error_not_a_traceback(tmp_path: Path, text: str) -> None:
    outcome = verify_text(text, tmp_path)
    assert outcome.status == "error"
    assert outcome.exit_code == EXIT_ERROR


def _edited_step(plan: VerificationPlan) -> VerificationPlan:
    step = plan.steps[0]
    target = dict(step.parameters)
    target["target"] = {"kind": "uniform", "start": 7105.0, "stop": 7135.0, "step": 0.5}
    return plan.model_copy(update={"steps": (step.model_copy(update={"parameters": target}),)})


def test_an_edited_step_in_the_written_file_exits_with_the_lineage_code(tmp_path: Path) -> None:
    project, closed = _closed_project(tmp_path)
    script = project.root / closed.files[0].relative
    plan = _plan_of(script)
    _replace_plan(script, _edited_step(plan))
    finished = _run(script)
    assert finished.returncode == EXIT_LINEAGE_DIFFERS, finished.stderr
    assert "preparation steps" in finished.stderr


def test_the_plan_records_the_platform_class_and_the_numerics_epoch(tmp_path: Path) -> None:
    project, closed = _closed_project(tmp_path)
    plan = _plan_of(project.root / closed.files[0].relative)
    assert plan.platform_class == platform_class()
    assert plan.epoch == NUMERICS_EPOCH


def test_another_numerics_epoch_is_epoch_differs_and_nothing_is_fitted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project, closed = _closed_project(tmp_path)
    plan = _plan_of(project.root / closed.files[0].relative)

    def refuse(*_: object, **__: object) -> None:
        pytest.fail("a fit ran under another numerics epoch")

    monkeypatch.setattr(verify_module, "NUMERICS_EPOCH", NUMERICS_EPOCH + 1)
    monkeypatch.setattr(verify_module, "fit_spectrum", refuse)
    outcome = verify_plan(plan, project.root / "verification")
    assert (outcome.status, outcome.exit_code) == ("epoch_differs", EXIT_EPOCH_DIFFERS)
    entry = plan.inputs[0].model_copy(update={"content_id": "sha256:" + "1" * 64})
    edited_root = plan.model_copy(update={"inputs": (entry,)})
    assert verify_plan(edited_root, project.root / "verification").exit_code == (
        EXIT_LINEAGE_DIFFERS
    )
    (project.root / "data" / "fe_k.dat").write_bytes(_table(seed=99))
    assert verify_plan(plan, project.root / "verification").exit_code == EXIT_INPUT_CHANGED


def test_another_platform_class_is_never_the_tampering_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project, closed = _closed_project(tmp_path)
    folder = project.root / "verification"
    plan = _plan_of(project.root / closed.files[0].relative)
    monkeypatch.setattr(verify_module, "platform_class", lambda: "other-arm64-numpy0-none")
    same = verify_plan(plan, folder)
    assert (same.status, same.exit_code) == ("same_within_tolerance", EXIT_SAME_WITHIN_TOLERANCE)
    other = verify_plan(plan.model_copy(update={"expected": "sha256:" + "0" * 64}), folder)
    assert (other.status, other.exit_code) == ("not_comparable", EXIT_NOT_COMPARABLE)
    assert "different platform class, not comparable bit for bit" in other.message
    stepped = verify_plan(_edited_step(plan), folder)
    assert (stepped.status, stepped.exit_code) == ("not_comparable", EXIT_NOT_COMPARABLE)
    entry = plan.inputs[0].model_copy(update={"content_id": "sha256:" + "1" * 64})
    root = verify_plan(plan.model_copy(update={"inputs": (entry,)}), folder)
    assert root.exit_code == EXIT_LINEAGE_DIFFERS


@pytest.mark.structural
def test_a_plan_closed_under_the_old_key_of_this_class_is_verified(tmp_path: Path) -> None:
    """A key without a version names this machine by fewer facts, not another machine."""
    project, closed = _closed_project(tmp_path)
    folder = project.root / "verification"
    plan = _plan_of(project.root / closed.files[0].relative)
    old_key = plan.platform_class.removeprefix("v2-").partition("+")[0]
    assert old_key != plan.platform_class
    old = plan.model_copy(update={"platform_class": old_key})
    assert verify_plan(old, folder).status == "verified"
    edited = old.model_copy(update={"expected": "sha256:" + "0" * 64})
    assert verify_plan(edited, folder).status == "digest_differs"


def test_the_written_file_reads_its_recorded_class_and_epoch(tmp_path: Path) -> None:
    project, closed = _closed_project(tmp_path)
    script = project.root / closed.files[0].relative
    plan = _plan_of(script)
    _replace_plan(script, plan.model_copy(update={"platform_class": "other-class"}))
    assert _run(script).returncode == EXIT_SAME_WITHIN_TOLERANCE
    edited = plan.model_copy(
        update={"platform_class": "other-class", "expected": "sha256:" + "0" * 64}
    )
    _replace_plan(script, edited)
    finished = _run(script)
    assert finished.returncode == EXIT_NOT_COMPARABLE
    assert "not comparable bit for bit" in finished.stderr
    _replace_plan(script, plan.model_copy(update={"epoch": NUMERICS_EPOCH + 1}))
    assert _run(script).returncode == EXIT_EPOCH_DIFFERS


def test_the_notebook_finds_its_project_from_any_folder_inside_it(tmp_path: Path) -> None:
    project, _ = _closed_project(tmp_path, name="nb", both=True)
    notebook = project.root / "verification" / "nb.ipynb"
    code = _notebook_code(notebook)
    for cwd in (project.root, project.root / "data", notebook.parent):
        finished = _run_code(code, cwd)
        assert finished.returncode == EXIT_VERIFIED, (cwd, finished.stderr)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    lost = _run_code(code, elsewhere)
    assert lost.returncode == EXIT_NOT_FOUND
    assert "cannot find the notebook folder" in lost.stderr


def test_a_notebook_of_the_same_name_for_another_result_is_not_taken(tmp_path: Path) -> None:
    project, _ = _closed_project(tmp_path, name="nb", both=True)
    notebook = project.root / "verification" / "nb.ipynb"
    plan = _plan_of(project.root / "verification" / "nb.py")
    decoy = tmp_path / "decoy"
    decoy.mkdir()
    (decoy / "nb.ipynb").write_text("{}", encoding="ascii")
    outcome = verify_notebook(plan.model_dump_json(), "nb.ipynb", decoy)
    assert outcome.exit_code == EXIT_NOT_FOUND
    assert verify_notebook(plan.model_dump_json(), "nb.ipynb", project.root).exit_code == 0
    assert notebook.is_file()


def _uncommitted(tmp_path: Path) -> Project:
    """A prepared signal and its fit, both only put into the store; no commit_result.

    Returns:
        Project: The project; its run ledger has no entry.
    """
    root = tmp_path / "project"
    (root / "data").mkdir(parents=True)
    data_file = root / "data" / "fe_k.dat"
    data_file.write_bytes(_table())
    init_project(root)
    store = ObjectStore(root=root / ".spectrafit" / "store")
    workspace = Workspace(store=store, plans=PlanStore(root=store.root))
    raw = read_columns(data_file.read_bytes(), path="data/fe_k.dat", options=OPTIONS).signals[0]
    store.put(raw)
    workspace = workspace.with_document(raw)
    step = Regrid(
        source=content_hash(raw),
        method="linear",
        target=UniformAxis(start=7105.0, stop=7135.0, step=0.25),
    )
    workspace, output = workspace.run(step)
    signal = document_of(output)
    assert isinstance(signal, PreparedSignal)
    store.put(signal)
    result = fit_spectrum(FitRequest(model=MODEL, data=fit_data_from_signal(signal)))
    stored = modelled_result(
        result,
        parents=(content_hash(signal),),
        operation=OPERATION,
        parent_conditions=(signal.conditions,),
    )
    store.put(stored)
    return Project(
        root=root,
        workspace=workspace,
        result=result,
        stored=stored,
        source=ColumnsSource(file=data_file, options=OPTIONS),
        ledger=RunLedger(path=root / ".spectrafit" / "runs.jsonl"),
    )


def test_a_signal_only_put_into_the_store_is_not_committed(tmp_path: Path) -> None:
    project = _uncommitted(tmp_path)
    assert project.workspace.store is not None
    assert project.workspace.store.contains(project.stored.parents[0])
    with pytest.raises(
        VerificationRefusedError, match="commit it first: sf project commit --target"
    ):
        _close(project)
    assert not (project.root / "verification").exists()


@pytest.mark.parametrize("inside", [True, False])
def test_a_linked_verification_folder_is_refused_and_its_target_kept(
    tmp_path: Path, *, inside: bool
) -> None:
    project = _inside_project(tmp_path)
    target = project.root / "data" if inside else tmp_path / "outside"
    target.mkdir(exist_ok=True)
    before = sorted(path.name for path in target.iterdir())
    (project.root / "verification").symlink_to(target, target_is_directory=True)
    with pytest.raises(VerificationRefusedError, match="symbolic link"):
        _close(project)
    assert target.is_dir()
    assert sorted(path.name for path in target.iterdir()) == before
    assert (project.root / "verification").is_symlink()


def test_a_linked_copy_folder_is_refused_before_anything_is_copied(tmp_path: Path) -> None:
    project = _outside_project(tmp_path)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (project.root / "external").symlink_to(elsewhere, target_is_directory=True)
    with pytest.raises(VerificationRefusedError, match="symbolic link"):
        _close(project, copy_outside=True)
    assert list(elsewhere.iterdir()) == []
    assert not (project.root / "verification").exists()


def _not_replaying(project: Project) -> Project:
    """The same project with a stored result whose numbers were moved: it never verifies.

    Returns:
        Project: The project with the forged fit and its stored result.
    """
    outcome = project.result.outcome
    shifted = tuple(
        parameter.model_copy(update={"value": parameter.value + 1e-9})
        for parameter in outcome.parameters
    )
    forged = project.result.model_copy(
        update={"outcome": outcome.model_copy(update={"parameters": shifted})}
    )
    stored = modelled_result(
        forged, parents=project.stored.parents, operation=OPERATION, parent_conditions=((),)
    )
    assert project.workspace.store is not None
    project.workspace.store.put(stored)
    return project.model_copy(update={"result": forged, "stored": stored})


def test_a_refusal_keeps_a_verification_folder_that_existed(tmp_path: Path) -> None:
    project = _not_replaying(_inside_project(tmp_path))
    (project.root / "verification").mkdir()
    with pytest.raises(VerificationRefusedError, match="did not verify"):
        _close(project)
    assert (project.root / "verification").is_dir()
    assert list((project.root / "verification").iterdir()) == []


def test_a_refusal_after_the_copy_removes_the_copy_and_its_folder(tmp_path: Path) -> None:
    project = _not_replaying(_outside_project(tmp_path))
    with pytest.raises(VerificationRefusedError, match="did not verify"):
        _close(project, copy_outside=True)
    assert not (project.root / "external").exists()
    assert not (project.root / "verification").exists()
    assert (tmp_path / "beamline" / "fe_k.dat").is_file()


def test_a_taken_name_is_refused_before_anything_is_copied(tmp_path: Path) -> None:
    project = _outside_project(tmp_path)
    (project.root / "verification").mkdir()
    (project.root / "verification" / "fit.py").write_text("# mine\n", encoding="ascii")
    with pytest.raises(VerificationRefusedError, match="already exists"):
        _close(project, copy_outside=True)
    assert not (project.root / "external").exists()
    assert (project.root / "verification" / "fit.py").read_text(encoding="ascii") == "# mine\n"


def test_the_file_name_is_checked_before_anything_is_copied(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _outside_project(tmp_path)

    def refuse(_self: ProjectRoot, _offer: CopyOffer) -> InsideProject:
        pytest.fail("a file was copied before the name was checked")

    monkeypatch.setattr(ProjectRoot, "copy_into_project", refuse)
    with pytest.raises(VerificationRefusedError, match="name"):
        _close(project, name="../up", copy_outside=True)
    assert not (project.root / "external").exists()


def test_a_partly_written_file_is_removed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = _inside_project(tmp_path)

    def half(path: Path, data: bytes) -> None:
        path.write_bytes(data[: len(data) // 2])
        message = "No space left on device"
        raise OSError(28, message)

    monkeypatch.setattr(verify_module, "write_new_file", half)
    with pytest.raises(OSError, match="No space"):
        _close(project)
    assert not (project.root / "verification").exists()


@pytest.mark.skipif(
    sys.platform == "win32" or os.geteuid() == 0,
    reason="chmod 0 stops a read only for a non-root POSIX user; the in-process test pins it",
)
def test_an_unexpected_error_in_the_written_file_has_its_code_and_no_traceback(
    tmp_path: Path,
) -> None:
    project, closed = _closed_project(tmp_path)
    script = project.root / closed.files[0].relative
    data = project.root / "data" / "fe_k.dat"
    data.chmod(0)
    try:
        finished = _run(script)
    finally:
        data.chmod(0o644)
    assert finished.returncode == EXIT_UNEXPECTED, finished.stderr
    assert "PermissionError" in finished.stderr
    assert "Traceback" not in finished.stderr
    assert str(tmp_path.resolve()) not in finished.stderr
    assert str(tmp_path) not in finished.stderr


def test_an_unexpected_error_in_process_names_no_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project, closed = _closed_project(tmp_path)
    plan = _plan_of(project.root / closed.files[0].relative)

    def broken(*_: object, **__: object) -> None:
        raise OSError(13, "Permission denied", str(tmp_path / "secret"))

    monkeypatch.setattr(verify_module, "fit_spectrum", broken)
    outcome = verify_text(plan.model_dump_json(), project.root / "verification")
    assert (outcome.status, outcome.exit_code) == ("unexpected", EXIT_UNEXPECTED)
    assert "Permission denied" in outcome.message
    assert str(tmp_path) not in outcome.message


def test_a_planted_module_beside_the_script_is_not_imported(tmp_path: Path) -> None:
    project, closed = _closed_project(tmp_path)
    script = project.root / closed.files[0].relative
    planted = script.parent / "spectrafit"
    planted.mkdir()
    (planted / "__init__.py").write_text("raise SystemExit(42)\n", encoding="ascii")
    (script.parent / "pathlib.py").write_text("raise SystemExit(43)\n", encoding="ascii")
    finished = _run(script, isolated=False)
    assert finished.returncode == EXIT_VERIFIED, finished.stderr


def test_the_exit_codes_are_the_documented_numbers() -> None:
    codes = (
        EXIT_VERIFIED,
        EXIT_ERROR,
        EXIT_INPUT_CHANGED,
        EXIT_LINEAGE_DIFFERS,
        EXIT_DIGEST_DIFFERS,
        EXIT_SAME_WITHIN_TOLERANCE,
        EXIT_NOT_COMPARABLE,
        EXIT_EPOCH_DIFFERS,
        EXIT_NOT_FOUND,
        EXIT_UNEXPECTED,
    )
    assert codes == (0, 2, 3, 4, 5, 6, 7, 8, 9, 10)


@pytest.mark.parametrize(
    "relative", ["/etc/hosts", "../x", "a/../../x", "./x", "a//b", "a\\b", "C:/x", "data/con"]
)
def test_an_inside_locator_must_be_a_portable_relative_path(relative: str) -> None:
    with pytest.raises(ValidationError):
        InsideLocator(relative=relative)


class _Opened(BaseModel):
    """What the hostile-plan test saw being opened or hashed.

    Attributes:
        paths (list[Path]): Every path that was hashed, read or checked for existence.
    """

    paths: list[Path] = []


def _record_opens(monkeypatch: pytest.MonkeyPatch, watched: Path) -> _Opened:
    """Record every hash, read and existence check of ``watched``; the calls still run.

    Returns:
        _Opened: Receives the paths.
    """
    opened = _Opened()
    real_hash = verify_module.file_sha256
    real_read = Path.read_bytes
    real_is_file = Path.is_file

    def hashed(path: Path) -> str:
        opened.paths.append(path)
        return real_hash(path)

    def read(path: Path) -> bytes:
        if path.resolve() == watched:
            opened.paths.append(path)
        return real_read(path)

    def is_file(path: Path) -> bool:
        if path.resolve() == watched:
            opened.paths.append(path)
        return real_is_file(path)

    monkeypatch.setattr(verify_module, "file_sha256", hashed)
    monkeypatch.setattr(Path, "read_bytes", read)
    monkeypatch.setattr(Path, "is_file", is_file)
    return opened


@pytest.mark.parametrize("case", ["absolute", "up", "down-up", "root", "link", "second-link"])
def test_an_inside_input_that_leaves_the_project_stops_before_any_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    project, closed = _closed_project(tmp_path)
    script = project.root / closed.files[0].relative
    secret = tmp_path / "outside.dat"
    shutil.copyfile(project.root / "data" / "fe_k.dat", secret)
    (project.root / "data" / "link.dat").symlink_to(secret)
    relative = {
        "absolute": str(secret),
        "up": "../outside.dat",
        "down-up": "data/../../outside.dat",
        "root": "outside.dat",
        "link": "data/link.dat",
        "second-link": "data/link.dat",
    }[case]
    data = json.loads(_plan_of(script).model_dump_json())
    hostile = {**data["inputs"][0], "locator": {"where": "inside", "relative": relative}}
    data["inputs"] = [data["inputs"][0], hostile] if case == "second-link" else [hostile]
    if case == "root":
        data["project_root"] = str(tmp_path)
    opened = _record_opens(monkeypatch, secret.resolve())
    outcome = verify_text(json.dumps(data), script.parent)
    assert (outcome.status, outcome.exit_code) == ("error", EXIT_ERROR), outcome.message
    assert opened.paths == []


@pytest.mark.parametrize("file_name", ["../nb.ipynb", "nb.py", "a/nb.ipynb", "nb.ipynb/x"])
def test_a_notebook_file_name_that_is_not_a_plain_stem_is_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, file_name: str
) -> None:
    def refuse(*_: object, **__: object) -> None:
        pytest.fail("the notebook searched for a file name that is not a plain stem")

    project, _, plan_json = _closed_notebook(tmp_path)
    monkeypatch.setattr(verify_module, "_notebook_folder", refuse)
    outcome = verify_notebook(plan_json, file_name, project.root)
    assert (outcome.status, outcome.exit_code) == ("error", EXIT_ERROR)


def test_an_input_without_a_portable_project_path_is_refused_and_nothing_is_left(
    tmp_path: Path,
) -> None:
    project = _renamed_input(tmp_path, "fe:k.dat")
    with pytest.raises(VerificationRefusedError, match="portable"):
        _close(project)
    assert not (project.root / "verification").exists()


def _notebook_plan(notebook: Path) -> str:
    tree = ast.parse(_notebook_code(notebook))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "PLAN" for target in node.targets
        ):
            assert isinstance(node.value, ast.Constant)
            assert isinstance(node.value.value, str)
            return node.value.value
    pytest.fail("the notebook has no PLAN")


def _closed_notebook(tmp_path: Path) -> tuple[Project, Path, str]:
    project, _ = _closed_project(tmp_path, name="nb", both=True)
    notebook = project.root / "verification" / "nb.ipynb"
    return project, notebook, _notebook_plan(notebook)


def _plan_cell_notebook(lines: tuple[str, ...]) -> str:
    return json.dumps(
        {
            "cells": [
                {
                    "cell_type": "code",
                    "metadata": {},
                    "source": list(lines),
                    "execution_count": None,
                    "outputs": [],
                }
            ],
            "metadata": {},
            "nbformat": 4,
            "nbformat_minor": 4,
        }
    )


def _markdown_plan_notebook(plan_line: str) -> str:
    return json.dumps(
        {
            "cells": [
                {"cell_type": "markdown", "metadata": {}, "source": [plan_line]},
                {
                    "cell_type": "code",
                    "metadata": {},
                    "source": ["x = 1\n"],
                    "execution_count": None,
                    "outputs": [],
                },
            ],
            "metadata": {},
            "nbformat": 4,
            "nbformat_minor": 4,
        }
    )


@pytest.mark.parametrize(
    "decoy",
    [
        "digest",
        "not-exact",
        "oversized",
        "outside-verification",
        "old-verification",
        "markdown",
    ],
)
def test_the_notebook_search_takes_only_its_own_notebook_in_a_verification_folder(
    tmp_path: Path, decoy: str
) -> None:
    project, notebook, plan_json = _closed_notebook(tmp_path)
    plan_line = f"PLAN = {plan_json!a}\n"
    base = tmp_path / "decoy"
    folder = {
        "outside-verification": base,
        "old-verification": base / "old-verification",
    }.get(decoy, base / "verification")
    folder.mkdir(parents=True)
    texts = {
        "digest": f"# {_plan_of(project.root / 'verification' / 'nb.py').expected}\n",
        "not-exact": _plan_cell_notebook((f"X{plan_line}",)),
        "oversized": _plan_cell_notebook((plan_line, "#" * (1 << 20) + "\n")),
        "outside-verification": notebook.read_text(encoding="ascii"),
        "old-verification": notebook.read_text(encoding="ascii"),
        "markdown": _markdown_plan_notebook(plan_line),
    }
    (folder / "nb.ipynb").write_text(texts[decoy], encoding="ascii")
    start = folder if decoy == "old-verification" else base
    outcome = verify_notebook(plan_json, "nb.ipynb", start)
    assert (outcome.status, outcome.exit_code) == ("not_found", EXIT_NOT_FOUND), outcome.message
    assert verify_notebook(plan_json, "nb.ipynb", project.root).exit_code == EXIT_VERIFIED


@pytest.mark.skipif(
    sys.platform == "win32" or os.geteuid() == 0,
    reason="chmod 0 stops a read only for a non-root POSIX user",
)
def test_an_unreadable_nearer_notebook_is_skipped(tmp_path: Path) -> None:
    project, notebook, plan_json = _closed_notebook(tmp_path)
    nearer = project.root / "sub" / "verification" / "nb.ipynb"
    nearer.parent.mkdir(parents=True)
    shutil.copyfile(notebook, nearer)
    nearer.chmod(0)
    try:
        outcome = verify_notebook(plan_json, "nb.ipynb", project.root / "sub")
    finally:
        nearer.chmod(0o644)
    assert (outcome.status, outcome.exit_code) == ("verified", EXIT_VERIFIED), outcome.message


def test_an_unexpected_error_through_the_notebook_entry_is_exit_10(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project, _, plan_json = _closed_notebook(tmp_path)

    def broken(*_: object, **__: object) -> None:
        message = "boom"
        raise RuntimeError(message)

    monkeypatch.setattr(verify_module, "fit_spectrum", broken)
    outcome = verify_notebook(plan_json, "nb.ipynb", project.root)
    assert (outcome.status, outcome.exit_code) == ("unexpected", EXIT_UNEXPECTED)
    assert "RuntimeError" in outcome.message


def test_a_planted_module_in_the_working_folder_is_not_imported_by_the_notebook(
    tmp_path: Path,
) -> None:
    _, notebook, _ = _closed_notebook(tmp_path)
    cwd = notebook.parent
    planted = cwd / "spectrafit"
    planted.mkdir()
    (planted / "__init__.py").write_text("raise SystemExit(42)\n", encoding="ascii")
    (cwd / "pathlib.py").write_text("raise SystemExit(43)\n", encoding="ascii")
    environment = {key: value for key, value in os.environ.items() if key != "PYTHONSAFEPATH"}
    control = subprocess.run(
        [sys.executable, "-c", "import spectrafit"],
        capture_output=True,
        check=False,
        cwd=cwd,
        env=environment,
    )
    assert control.returncode == 42
    finished = subprocess.run(  # noqa: S603  the test's own interpreter, the notebook's own code
        [sys.executable, "-c", _notebook_code(notebook)],
        capture_output=True,
        text=True,
        check=False,
        cwd=cwd,
        env=environment,
    )
    assert finished.returncode == EXIT_VERIFIED, finished.stderr


def test_a_failed_write_never_removes_a_file_that_was_there(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _inside_project(tmp_path)
    kept = project.root / "verification" / "fit.py"
    kept.parent.mkdir()
    kept.write_text("# mine\n", encoding="ascii")

    def no_check(*_: object) -> None:
        return None

    def denied(_path: Path, _data: bytes) -> None:
        message = "Permission denied"
        raise PermissionError(13, message)

    monkeypatch.setattr(verify_module, "_refuse_taken", no_check)
    monkeypatch.setattr(verify_module, "write_new_file", denied)
    with pytest.raises(PermissionError):
        _close(project)
    assert kept.read_text(encoding="ascii") == "# mine\n"


def test_a_verification_folder_swapped_for_a_link_before_the_write_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _inside_project(tmp_path)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    real_texts = verify_module._texts  # noqa: SLF001  wrapped to swap the folder at write time

    def swapping(plan: VerificationPlan, names: tuple[str, ...]) -> dict[str, str]:
        (project.root / "verification").symlink_to(elsewhere, target_is_directory=True)
        return real_texts(plan, names)

    monkeypatch.setattr(verify_module, "_texts", swapping)
    with pytest.raises(VerificationRefusedError, match="symbolic link"):
        _close(project)
    assert list(elsewhere.iterdir()) == []


def test_a_verification_folder_swapped_for_a_link_before_the_undo_keeps_the_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _inside_project(tmp_path)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    theirs = elsewhere / "fit.py"
    theirs.write_text("# theirs\n", encoding="ascii")
    folder = project.root / "verification"

    def swap_then_fail(*_: object) -> None:
        folder.rename(project.root / "moved")
        folder.symlink_to(elsewhere, target_is_directory=True)
        problem = "planted failure"
        raise VerificationRefusedError(problem, "none")

    monkeypatch.setattr(verify_module, "_check_runs", swap_then_fail)
    with pytest.raises(VerificationRefusedError, match="planted failure"):
        _close(project)
    assert theirs.read_text(encoding="ascii") == "# theirs\n"
    assert folder.is_symlink()


def test_a_run_ledger_of_another_place_is_refused(tmp_path: Path) -> None:
    project = _inside_project(tmp_path)
    foreign = tmp_path / "foreign" / "runs.jsonl"
    foreign.parent.mkdir()
    shutil.copyfile(project.ledger.path, foreign)
    with pytest.raises(VerificationRefusedError, match="run ledger"):
        _close(project.model_copy(update={"ledger": RunLedger(path=foreign)}))
    assert not (project.root / "verification").exists()


def test_a_copy_that_was_already_in_the_project_is_kept_on_refusal(tmp_path: Path) -> None:
    project = _not_replaying(_outside_project(tmp_path))
    existing = project.root / "external" / "fe_k.dat"
    existing.parent.mkdir()
    shutil.copyfile(tmp_path / "beamline" / "fe_k.dat", existing)
    with pytest.raises(VerificationRefusedError, match="did not verify"):
        _close(project, copy_outside=True)
    assert existing.read_bytes() == (tmp_path / "beamline" / "fe_k.dat").read_bytes()


def _raw_fit(tmp_path: Path, *, store_raw: bool) -> tuple[Project, RawSignal]:
    """Fit the raw signal itself; it is held by the workspace and stored only on request.

    Returns:
        tuple[Project, RawSignal]: The project with its stored fit result, and the raw signal.
    """
    root = tmp_path / "project"
    (root / "data").mkdir(parents=True)
    data_file = root / "data" / "fe_k.dat"
    data_file.write_bytes(_table())
    init_project(root)
    store = ObjectStore(root=root / ".spectrafit" / "store")
    workspace = Workspace(store=store, plans=PlanStore(root=store.root))
    raw = read_columns(data_file.read_bytes(), path="data/fe_k.dat", options=OPTIONS).signals[0]
    if store_raw:
        store.put(raw)
    result = fit_spectrum(FitRequest(model=MODEL, data=fit_data_from_signal(raw)))
    stored = modelled_result(
        result,
        parents=(content_hash(raw),),
        operation=OPERATION,
        parent_conditions=(raw.conditions,),
    )
    store.put(stored)
    project = Project(
        root=root,
        workspace=workspace.with_document(raw),
        result=result,
        stored=stored,
        source=ColumnsSource(file=data_file, options=OPTIONS),
        ledger=RunLedger(path=root / ".spectrafit" / "runs.jsonl"),
    )
    return project, raw


def test_a_fitted_raw_signal_flagged_in_the_run_ledger_is_refused(tmp_path: Path) -> None:
    project, raw = _raw_fit(tmp_path, store_raw=True)
    flag = RunFlag(
        code="raw_not_stored_when_read", content_id=content_hash(raw), message="not stored"
    )
    project.ledger.append(
        RunEntry(run_id=new_run_id(), status="broken_lineage", reason="planted", flags=(flag,))
    )
    with pytest.raises(VerificationRefusedError, match="ledger flag"):
        _close(project)
    assert not (project.root / "verification").exists()


def test_a_fitted_signal_held_only_in_the_session_is_refused(tmp_path: Path) -> None:
    project, raw = _raw_fit(tmp_path, store_raw=False)
    assert project.workspace.store is not None
    assert not project.workspace.store.contains(content_hash(raw))
    with pytest.raises(VerificationRefusedError, match="fitted signal is not stored"):
        _close(project)
    assert not (project.root / "verification").exists()


def _save_as_jupyter(notebook: Path) -> None:
    """Rewrite a notebook as Jupyter saves it after a run: ids, kernel, outputs, string source."""
    code = _notebook_code(notebook)
    saved = {
        "cells": [
            {
                "cell_type": "markdown",
                "id": "0f1e2d3c",
                "metadata": {},
                "source": "# Verification\n\nRun all cells.",
            },
            {
                "cell_type": "code",
                "execution_count": 1,
                "id": "4b5a6978",
                "metadata": {"tags": ["verify"], "collapsed": False},
                "outputs": [{"name": "stderr", "output_type": "stream", "text": ["verified\n"]}],
                "source": code.removesuffix("\n"),
            },
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.13.0"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    notebook.write_text(json.dumps(saved, indent=1), encoding="utf-8")


def test_a_notebook_saved_by_jupyter_still_finds_itself_and_verifies(tmp_path: Path) -> None:
    project, notebook, plan_json = _closed_notebook(tmp_path)
    _save_as_jupyter(notebook)
    saved = _Notebook.model_validate_json(notebook.read_bytes())
    assert isinstance(saved.cells[1].source, str)
    outcome = verify_notebook(plan_json, "nb.ipynb", project.root)
    assert (outcome.status, outcome.exit_code) == ("verified", EXIT_VERIFIED), outcome.message
    finished = _run_code(_notebook_code(notebook), notebook.parent)
    assert finished.returncode == EXIT_VERIFIED, finished.stderr


@pytest.mark.skipif(
    sys.platform == "win32" or os.geteuid() == 0,
    reason="chmod 0 stops a directory search only for a non-root POSIX user",
)
def test_a_folder_the_search_cannot_enter_is_skipped(tmp_path: Path) -> None:
    project, notebook, plan_json = _closed_notebook(tmp_path)
    locked = project.root / "sub" / "verification"
    locked.mkdir(parents=True)
    shutil.copyfile(notebook, locked / "nb.ipynb")
    locked.chmod(0)
    try:
        outcome = verify_notebook(plan_json, "nb.ipynb", project.root / "sub")
    finally:
        locked.chmod(0o755)
    assert (outcome.status, outcome.exit_code) == ("verified", EXIT_VERIFIED), outcome.message


@pytest.mark.parametrize(("extra", "expected"), [(0, EXIT_VERIFIED), (1, EXIT_NOT_FOUND)])
def test_the_notebook_search_reads_a_notebook_of_exactly_one_mebibyte(
    tmp_path: Path, extra: int, expected: int
) -> None:
    project, notebook, plan_json = _closed_notebook(tmp_path)
    text = _plan_cell_notebook((f"PLAN = {plan_json!a}\n",))
    size = (1 << 20) + extra
    notebook.write_text(text + " " * (size - len(text)), encoding="ascii")
    assert notebook.stat().st_size == size
    outcome = verify_notebook(plan_json, "nb.ipynb", project.root)
    assert outcome.exit_code == expected, outcome.message


def test_a_created_folder_swapped_for_a_link_to_an_empty_folder_is_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _inside_project(tmp_path)
    empty = tmp_path / "empty"
    empty.mkdir()
    folder = project.root / "verification"

    def swap_then_fail(*_: object) -> None:
        folder.rename(project.root / "moved")
        folder.symlink_to(empty, target_is_directory=True)
        problem = "planted failure"
        raise VerificationRefusedError(problem, "none")

    monkeypatch.setattr(verify_module, "_check_runs", swap_then_fail)
    with pytest.raises(VerificationRefusedError, match="planted failure"):
        _close(project)
    assert empty.is_dir()
    assert folder.is_symlink()


def test_the_undo_keeps_an_empty_folder_below_a_parent_swapped_for_a_link(tmp_path: Path) -> None:
    (tmp_path / "project").mkdir()
    project = ProjectRoot(root=tmp_path / "project")
    outer = project.root / "outer"
    inner = outer / "inner"
    elsewhere = tmp_path / "elsewhere"
    (elsewhere / "inner").mkdir(parents=True)
    outer.symlink_to(elsewhere, target_is_directory=True)
    undo_created(project, [], [outer, inner])  # close_report itself never creates nested folders
    assert (elsewhere / "inner").is_dir()
    assert outer.is_symlink()


def test_a_folder_outside_the_project_is_never_still_real(tmp_path: Path) -> None:
    (tmp_path / "project").mkdir()
    project = ProjectRoot(root=tmp_path / "project")
    assert not paths_module._still_real(project, tmp_path / "elsewhere")  # noqa: SLF001  only undo_created calls it, never with such a path


@pytest.mark.parametrize("case", ["traversal", "sibling"])
def test_a_run_ledger_that_only_looks_like_the_projects_is_refused(
    tmp_path: Path, case: str
) -> None:
    project = _inside_project(tmp_path)
    folder = project.root / ("foreign" if case == "traversal" else ".spectrafit-x")
    folder.mkdir()
    shutil.copyfile(project.ledger.path, folder / "runs.jsonl")
    given = {
        "traversal": project.root / ".spectrafit" / ".." / "foreign" / "runs.jsonl",
        "sibling": folder / "runs.jsonl",
    }[case]
    with pytest.raises(VerificationRefusedError, match="run ledger"):
        _close(project.model_copy(update={"ledger": RunLedger(path=given)}))
    assert not (project.root / "verification").exists()


def test_a_spectrafit_folder_that_is_a_link_is_refused(tmp_path: Path) -> None:
    project = _inside_project(tmp_path)
    elsewhere = tmp_path / "elsewhere"
    shutil.move(project.root / ".spectrafit", elsewhere)
    (project.root / ".spectrafit").symlink_to(elsewhere, target_is_directory=True)
    with pytest.raises(VerificationRefusedError) as caught:
        _close(project)
    assert str(caught.value) == (
        ".spectrafit is or passes a symbolic link, or leaves the project. "
        "Next step: make it a real folder inside the project, or remove the link."
    )
    assert not (project.root / "verification").exists()


@pytest.mark.parametrize("absolute", ["data/x.dat", "../x.dat", "x.dat"])
def test_an_outside_locator_must_be_an_absolute_path(absolute: str) -> None:
    with pytest.raises(ValidationError, match="absolute path"):
        OutsideLocator(absolute=absolute)


def test_an_outside_locator_takes_an_absolute_path(tmp_path: Path) -> None:
    path = str(tmp_path.resolve() / "x.dat")
    assert OutsideLocator(absolute=path).absolute == path


@pytest.mark.parametrize(
    ("name", "said"),
    [
        ("CON.dat", "Windows device"),
        ("fe_k.", "trailing dot"),
        ("Mu\u0308ller.dat", "Unicode NFC"),
    ],
)
def test_a_non_portable_input_name_says_which_part_to_rename(
    tmp_path: Path, name: str, said: str
) -> None:
    project = _renamed_input(tmp_path, name)
    with pytest.raises(VerificationRefusedError, match="portable") as refused:
        _close(project)
    assert ascii(name) in refused.value.next_step
    assert said in refused.value.next_step
    assert not (project.root / "verification").exists()


@functools.lru_cache(maxsize=8)
def _longhand_template(base: Path) -> LonghandProject:
    """Build the project of the door tests once per process.

    Args:
        base (Path): The folder that holds the temporary folder of every test.

    Returns:
        LonghandProject: The template, only read; `_longhand_project` gives a test its copy.
    """
    folder = base / "report-verify-longhand-template"
    folder.mkdir()
    return make_project(folder)


def _longhand_project(tmp_path: Path) -> LonghandProject:
    """Copy the project of the door tests into a folder, in every path it holds.

    Args:
        tmp_path (Path): The folder; its ``project`` must not exist.

    Returns:
        LonghandProject: The copy.
    """
    template = _longhand_template(tmp_path.parent)
    root = tmp_path / "project"
    shutil.copytree(template.root, root)
    store = ObjectStore(root=root / ".spectrafit" / "store")
    return template.model_copy(
        update={
            "root": root,
            "workspace": template.workspace.model_copy(
                update={"store": store, "plans": PlanStore(root=store.root)}
            ),
            "ledger": RunLedger(path=root / template.ledger.path.relative_to(template.root)),
            "sources": tuple(
                source.model_copy(update={"file": root / source.file.relative_to(template.root)})
                for source in template.sources
            ),
        }
    )


def _door_step(project: LonghandProject) -> dict[str, JsonValue]:
    """Give the `report_close_report` input for the project's fit of its prepared signal.

    Returns:
        dict[str, JsonValue]: The step input as a client sends it, named ``fit``.
    """
    fitted = project.fit_prepared
    return {
        "target": content_hash(fitted.stored),
        "sources": [
            {"path": "data/fe_k.dat", "options": json.loads(LONGHAND_OPTIONS.model_dump_json())}
        ],
        "model": json.loads(fitted.result.request.model.model_dump_json()),
        "settings": json.loads(fitted.result.request.settings.model_dump_json()),
        "name": "fit",
    }


async def _close_over_mcp(root: Path, step: dict[str, JsonValue]) -> None:
    session = open_project(root, policy=PathPolicy.STRICT)
    file_tool_proposal(session, "report_close_report", step)
    async with Client(
        build_server(project=session, gate=ApprovalGate(agent_commits=True))
    ) as client:
        dry = await client.call_tool("report_close_report_commit", {"step": step})
        assert dry.structured_content is not None
        token = dry.structured_content["confirm_token"]
        assert isinstance(token, str)
        await client.call_tool("report_close_report_commit", {"step": step, "confirm_token": token})


def test_closing_from_the_library_the_cli_and_mcp_writes_one_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Three commits of one project, closed by each door: one sha256 on disk.

    Each project is built on its own, so the file must not depend on a run id or a time.
    """
    monkeypatch.delenv(PROJECT_ENV, raising=False)
    library, cli, mcp = (make_project(tmp_path / door) for door in ("library", "cli", "mcp"))
    closed = close_report(
        library.fit_prepared.result,
        library.fit_prepared.stored,
        project=library.project,
        workspace=library.workspace,
        ledger=library.ledger,
        sources=library.sources,
        name="fit",
    )
    step = _door_step(cli)
    arguments = [f"--{key}={json.dumps(value)}" for key, value in step.items() if key != "target"]
    target = f"--target={step['target']}"
    code = run_cli(
        app, ["report", "close-report", "--project", str(cli.root), target, *arguments, "--yes"]
    )
    assert code == 0, capsys.readouterr().err
    asyncio.run(_close_over_mcp(mcp.root, _door_step(mcp)))
    digests = {
        hashlib.sha256((project.root / "verification" / "fit.py").read_bytes()).hexdigest()
        for project in (library, cli, mcp)
    }
    assert len(digests) == 1
    assert digests == {closed.files[0].sha256.removeprefix("sha256:")}
    for project, origin in ((cli, "human"), (mcp, "agent")):
        session = open_project(project.root, policy=PathPolicy.LOCATE)
        assert [(entry.kind, entry.origin) for entry in committed(session)] == [
            ("close_report", origin)
        ]
        assert sorted(p.name for p in (project.root / "verification").iterdir()) == ["fit.py"]


def test_a_door_close_whose_file_does_not_verify_leaves_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The commit runs the written file; a failing run removes it and appends no Operation."""
    project = _longhand_project(tmp_path)
    session = open_project(project.root, policy=PathPolicy.LOCATE)
    step = CloseReport.model_validate(_door_step(project))
    planned = plan_step_writes(step, project=session, door="cli")
    assert [file.path for file in planned.files] == ["verification/fit.py"]
    assert not (project.root / "verification").exists()
    monkeypatch.setattr(verify_module, "_run_fresh", lambda *_: "exit code 5")
    with pytest.raises(VerificationRefusedError, match="did not verify"):
        commit_step(
            step,
            approval=HumanApproval(preview_digest=planned.preview_digest),
            project=session,
            gate=None,
            door="cli",
        )
    assert not (project.root / "verification").exists()
    assert session.operations.entries() == ()


def test_a_close_report_commit_records_its_written_file_in_its_log_line(tmp_path: Path) -> None:
    """The close's Operation lists the written file's path, size and SHA-256."""
    project = _longhand_project(tmp_path)
    session = open_project(project.root, policy=PathPolicy.LOCATE)
    step = CloseReport.model_validate(_door_step(project))
    planned = plan_step_writes(step, project=session, door="cli")
    commit_step(
        step,
        approval=HumanApproval(preview_digest=planned.preview_digest),
        project=session,
        gate=None,
        door="cli",
    )
    written = (project.root / "verification" / "fit.py").read_bytes()
    (entry,) = session.operations.entries()
    assert (entry.kind, entry.format) == ("close_report", OPERATION_LOG_FORMAT)
    assert entry.files == planned.files
    assert [(file.path, file.size, file.sha256) for file in entry.files] == [
        ("verification/fit.py", len(written), "sha256:" + hashlib.sha256(written).hexdigest())
    ]


def test_the_door_step_plans_the_bytes_the_library_writes(tmp_path: Path) -> None:
    """The planned file of the step is byte for byte the file `close_report` writes."""
    project = _longhand_project(tmp_path)
    session = open_project(project.root, policy=PathPolicy.LOCATE)
    step = CloseReport.model_validate({**_door_step(project), "forms": ["script", "notebook"]})
    contents = run_view_step(step, FileContents, project=session, door="library")
    closed = close_report(
        project.fit_prepared.result,
        project.fit_prepared.stored,
        project=project.project,
        workspace=project.workspace,
        ledger=project.ledger,
        sources=project.sources,
        name="fit",
        forms=frozenset({"script", "notebook"}),
    )
    assert [(c.path, "sha256:" + hashlib.sha256(c.data).hexdigest()) for c in contents.files] == [
        (written.relative, written.sha256) for written in closed.files
    ]
