"""Refusals and checks of the Longhand export that close gaps in its doors, paths and identifiers.

The writer never writes outside the ``longhand`` folder: the file name of a `LonghandText` is
a plain ASCII stem with ``.py`` or ``.ipynb``, and the writer checks it again. The view
step exports only a target of the bound project: a linked run ledger is refused under every
policy. A planted module beside a generated script, or in a notebook's working folder,
is never imported. The refusals for a fit of a fit, a step the api flavour cannot
write, a root that is no raw signal and a file that reads to another signal are reached by
behaviour. The IR fields that become code identifiers take only Python identifiers that
are no keyword. A redacted export of a signal target names only a next step that exists.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError
from tests.longhand_project import (
    MODEL,
    OPERATION,
    OPTIONS,
    Project,
    export,
    make_project,
    run_code,
    save,
)

import spectrafit.report.longhand.export as export_module
import spectrafit.report.longhand.program as program_module
from spectrafit.fitting import modelled_result
from spectrafit.fitting.fit_step import with_profile
from spectrafit.model.components import qualified
from spectrafit.project.hashing import content_hash
from spectrafit.project.identities import result_digest
from spectrafit.project.operations import run_view_step
from spectrafit.project.recipe import Lineage, Recipe, RecipeRoot, Workspace
from spectrafit.project.session import (
    PathOutsideProjectError,
    PathPolicy,
    ProjectBindingError,
    open_project,
)
from spectrafit.reading import ColumnsOptions
from spectrafit.report.longhand.export import LonghandText, export_longhand, write_longhand
from spectrafit.report.longhand.ir import (
    CheckDigest,
    FitAndRebuild,
    ReferenceSpec,
    StepInput,
    Term,
    XExpr,
)
from spectrafit.report.longhand.program import LonghandRefusedError
from spectrafit.report.longhand.step import LonghandExport, LonghandSource
from spectrafit.report.longhand.targets import StepRefusal
from spectrafit.report.verify import ColumnsSource
from spectrafit.schema import Document
from spectrafit.steps import Step
from spectrafit.steps.paths import ProjectPath

DIGEST = "sha256:" + "ab" * 32


@pytest.mark.parametrize(
    "name", ["../../escaped.py", "a/b.py", "/srv/abs.py", "été.py", "x.txt", ".py"]
)
def test_a_file_name_that_is_not_a_plain_stem_is_no_longhand_text(name: str) -> None:
    with pytest.raises(ValidationError, match="file_name"):
        LonghandText(text="x = 1\n", sha256=DIGEST, file_name=name, outside=())


@pytest.mark.parametrize("name", ["../../escaped.py", "a/b.py", "/srv/abs.py", "é.py"])
def test_the_writer_refuses_a_name_that_escapes_even_unvalidated(tmp_path: Path, name: str) -> None:
    project = make_project(tmp_path)
    # model_construct skips validation on purpose: it plants the bad name the writer must refuse.
    planted = LonghandText.model_construct(
        text="x = 1\n", sha256=DIGEST, file_name=name, outside=()
    )
    before = sorted(tmp_path.rglob("*"))
    with pytest.raises(LonghandRefusedError, match="plain stem"):
        write_longhand(planted, project=project.project)
    assert sorted(tmp_path.rglob("*")) == before


def _step(project: Project) -> LonghandExport:
    return LonghandExport(
        target=content_hash(project.prepared),
        sources=(
            LonghandSource(path=ProjectPath.model_validate("data/fe_k.dat"), options=OPTIONS),
        ),
    )


@pytest.mark.parametrize("policy", [PathPolicy.LOCATE, PathPolicy.STRICT])
def test_a_linked_run_ledger_is_refused_under_every_policy(
    tmp_path: Path, policy: PathPolicy
) -> None:
    bound = make_project(tmp_path / "a")
    other = make_project(tmp_path / "b")
    ledger = bound.root / ".spectrafit" / "runs.jsonl"
    session = open_project(bound.root, policy=policy)
    ledger.unlink()
    ledger.symlink_to(other.root / ".spectrafit" / "runs.jsonl")
    with pytest.raises(ProjectBindingError, match="is a symbolic link"):
        open_project(bound.root, policy=policy)
    with pytest.raises((LonghandRefusedError, PathOutsideProjectError)):
        run_view_step(_step(other), LonghandText, project=session, door="library")


def test_the_step_refuses_to_run_without_a_bound_session(tmp_path: Path) -> None:
    project = make_project(tmp_path)
    session = open_project(project.root, policy=PathPolicy.LOCATE)
    from spectrafit.project.session import resolve_step_paths  # noqa: PLC0415  # the runner

    resolved = resolve_step_paths(_step(project), project=session)
    with pytest.raises(LonghandRefusedError, match="bound project"):
        resolved.run(None)
    made = resolved.run(session.fetch)
    assert made.text


def _plant(folder: Path, module: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / (module + ".py")).write_text("raise SystemExit(77)\n", encoding="utf-8")


def test_a_planted_module_beside_the_script_is_not_imported(tmp_path: Path) -> None:
    project = make_project(tmp_path)
    made = export(
        project,
        content_hash(project.fit_raw.stored),
        fit=project.fit_raw.result,
        flavour="standalone",
    )
    path = save(project, made)
    for module in ("scipy", "numpy", "hashlib"):
        _plant(path.parent, module)
    finished = subprocess.run(  # noqa: S603  the test's own interpreter on the file it wrote
        [sys.executable, str(path)],
        capture_output=True,
        text=True,
        check=False,
        cwd=tmp_path,
        timeout=600,
    )
    assert finished.returncode == 0, finished.stderr


def test_a_planted_module_in_the_notebook_working_folder_is_not_imported(tmp_path: Path) -> None:
    project = make_project(tmp_path)
    made = export(project, content_hash(project.prepared), form="notebook")
    save(project, made)
    cwd = project.root / "data"
    _plant(cwd, "spectrafit")
    from tests.test_longhand import notebook_code  # noqa: PLC0415  # one shared reader

    code = notebook_code(made.text)
    finished = subprocess.run(  # noqa: S603  the test's own interpreter, not isolated on purpose
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        cwd=cwd,
        timeout=600,
    )
    assert finished.returncode == 0, finished.stderr
    assert run_code(code, cwd).returncode == 0


def test_a_fit_of_a_fit_result_is_refused_by_the_step(tmp_path: Path) -> None:
    project = make_project(tmp_path)
    inner = project.fit_raw
    outer = modelled_result(
        inner.result,
        parents=(content_hash(inner.stored),),
        operation=OPERATION,
        parent_conditions=((),),
    )
    store = project.workspace.store
    assert store is not None
    store.put(outer)
    session = open_project(project.root, policy=PathPolicy.LOCATE)
    step = LonghandExport(
        target=content_hash(outer),
        sources=_step(project).sources,
        model=inner.result.request.model,
    )
    with pytest.raises(LonghandRefusedError, match="is not a signal"):
        run_view_step(step, LonghandText, project=session, door="library")


def test_a_fit_with_profile_intervals_is_refused_before_a_file_is_copied(tmp_path: Path) -> None:
    project = make_project(tmp_path, outside=True)
    fit = project.fit_raw
    stored = with_profile(fit.stored, fit.result, (qualified(MODEL.components[1], "slope"),))
    store = project.workspace.store
    assert store is not None
    store.put(stored)
    before = sorted(project.root.rglob("*"))
    with pytest.raises(LonghandRefusedError, match="profile intervals") as refused:
        export_longhand(
            content_hash(stored),
            flavour="api",
            form="script",
            project=project.project,
            workspace=project.workspace,
            ledger=project.ledger,
            sources=project.sources,
            fit=fit.result,
            copy_outside=True,
        )
    assert "without a profile" in refused.value.next_step
    assert sorted(project.root.rglob("*")) == before


def test_a_step_the_api_flavour_cannot_write_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = make_project(tmp_path)

    def refused(_step_class: type[Step], _flavour: str) -> StepRefusal:
        return StepRefusal(reason="the step class is not defined at module level")

    monkeypatch.setattr(program_module, "step_rule", refused)
    with pytest.raises(LonghandRefusedError, match="cannot be written"):
        export(project, content_hash(project.prepared))


def test_a_root_that_is_no_raw_signal_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = make_project(tmp_path)
    prepared = project.prepared
    real = export_module.lineage_of

    def lying(document: Document, workspace: Workspace) -> Lineage:
        found = real(document, workspace)
        assert isinstance(found, Lineage)
        root = RecipeRoot(content_id=content_hash(prepared), result_digest=result_digest(prepared))
        recipe = Recipe(roots=(root,), steps=found.recipe.steps)
        return Lineage(recipe=recipe, step_outputs=found.step_outputs)

    monkeypatch.setattr(export_module, "lineage_of", lying)
    with pytest.raises(LonghandRefusedError, match="not a raw signal"):
        export(project, content_hash(prepared))


def test_a_file_that_reads_to_another_signal_is_no_source(tmp_path: Path) -> None:
    project = make_project(tmp_path)
    other = ColumnsOptions.model_validate(
        {**OPTIONS.model_dump(mode="json"), "value_unit": "counts"}
    )
    with pytest.raises(LonghandRefusedError, match="no given file reads"):
        export_longhand(
            content_hash(project.raw),
            flavour="api",
            form="script",
            project=project.project,
            workspace=project.workspace,
            ledger=project.ledger,
            sources=(ColumnsSource(file=project.sources[0].file, options=other),),
        )


@pytest.mark.parametrize("name", ["a b", "x;import os", "1x", "class", "def", "", "a.b"])
def test_an_identifier_field_takes_only_a_python_identifier(name: str) -> None:
    with pytest.raises(ValidationError):
        Term(kind=name, values=(0,))
    with pytest.raises(ValidationError):
        ReferenceSpec(kind=name, parameters=("a",), body=XExpr())
    with pytest.raises(ValidationError):
        ReferenceSpec(kind="k", parameters=(name,), body=XExpr())
    with pytest.raises(ValidationError):
        CheckDigest(document=name, expected=DIGEST)
    with pytest.raises(ValidationError):
        FitAndRebuild(signal=name, model={}, settings={}, operation={}, units={}, conditions=())
    with pytest.raises(ValidationError):
        StepInput(field="source", documents=(name,), many=False)
    assert Term(kind="gaussian", values=(0,)).kind == "gaussian"


def test_a_redacted_signal_export_names_only_a_next_step_that_exists(tmp_path: Path) -> None:
    project = make_project(tmp_path, outside=True)
    with pytest.raises(LonghandRefusedError) as refused:
        export(project, content_hash(project.raw), redacted=True)
    assert "accept the copy" not in str(refused.value)
    assert "copy the file into the project" in str(refused.value)
    with pytest.raises(LonghandRefusedError, match="accept the copy"):
        export(
            project,
            content_hash(project.fit_raw.stored),
            fit=project.fit_raw.result,
            redacted=True,
        )
    assert os.sep
