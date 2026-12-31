"""Longhand export of every ledger target kind, run in a fresh process.

The `api` flavour of every document type of the project registry that is no typed exclusion (a raw
signal, a prepared signal and a fit result), as a percent script and as a notebook, runs with
``python -I`` (or plain ``python``) and reproduces the stored ResultDigest. The notebook's code
cells run in one fresh process from any folder of its project, joined and one by one in an IPython
shell; `tests/test_longhand_notebook.py` runs notebooks with ``jupyter nbconvert``. The `standalone`
flavour of a fit of the raw signal imports only NumPy, SciPy and the standard library (an import
scan, and a run that refuses any ``spectrafit`` import), exits with 0 and passes the result check:
the RSS at the stored values matches to 1e-9 and the refit lies within 0.1 stored standard
uncertainties; with the solver call removed it fails. What the standalone flavour cannot write is
refused with a typed error.
"""

import ast
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import BaseModel, JsonValue, TypeAdapter
from tests.longhand_project import (
    OPTIONS,
    Project,
    export,
    make_project,
    run_code,
    run_file,
    save,
)

from spectrafit.model.components import (
    AreaRatioTie,
    FitModel,
    GaussianPeak,
    OffsetTie,
    ParameterSpec,
    RatioTie,
    TrueVoigtPeak,
    qualified,
)
from spectrafit.project import REGISTRY
from spectrafit.project.annotations import Annotation
from spectrafit.project.hashing import content_hash
from spectrafit.project.identities import new_run_id, result_digest
from spectrafit.project.ledger import RunEntry, RunFlag
from spectrafit.project.recipe import PlanStore, Workspace
from spectrafit.report.longhand.export import export_longhand, plan_longhand
from spectrafit.report.longhand.ir import Flavour, Form
from spectrafit.report.longhand.layout import render_program
from spectrafit.report.longhand.program import (
    LonghandPlan,
    LonghandRefusedError,
    api_program,
    standalone_program,
)
from spectrafit.report.longhand.targets import EXCLUDED_TYPES, STANDALONE_STEP_REFUSAL, TARGET_KINDS
from spectrafit.report.verify import EXIT_DIGEST_DIFFERS, EXIT_NOT_FOUND, ColumnsSource

FORMS: tuple[Form, ...] = ("script", "notebook")
LEDGER_TARGETS = tuple(sorted({model.DOC_TYPE for model in REGISTRY.types()} - set(EXCLUDED_TYPES)))
"""The target kinds as the project registry gives them, not a list of this file."""


@pytest.fixture(scope="module")
def project(tmp_path_factory: pytest.TempPathFactory) -> Project:
    return make_project(tmp_path_factory.mktemp("longhand"))


def _targets(project: Project) -> dict[str, tuple[str, bool]]:
    return {
        "raw_signal": (content_hash(project.raw), False),
        "prepared_signal": (content_hash(project.prepared), False),
        "modelled_result": (content_hash(project.fit_prepared.stored), True),
    }


def notebook_code(text: str) -> str:
    """Join the code cells of a notebook, in order.

    Args:
        text (str): The notebook JSON.

    Returns:
        str: The code.
    """
    notebook = _Notebook.model_validate_json(text)
    return "\n".join("".join(cell.source) for cell in notebook.cells if cell.cell_type == "code")


class _Cell(BaseModel):
    """A notebook cell as far as the test reads it."""

    cell_type: str
    source: tuple[str, ...]


class _Notebook(BaseModel):
    """A notebook as far as the test reads it."""

    cells: tuple[_Cell, ...]


def test_the_replayed_kinds_are_the_targets_of_the_registry(project: Project) -> None:
    """A new document type fails here until it is excluded with a reason or has a replay case."""
    assert set(_targets(project)) == set(LEDGER_TARGETS) == set(TARGET_KINDS)


@pytest.mark.parametrize("kind", LEDGER_TARGETS)
@pytest.mark.parametrize("form", FORMS)
def test_the_api_export_of_every_target_kind_reproduces_the_stored_digest(
    project: Project, kind: str, form: Form
) -> None:
    target, with_fit = _targets(project)[kind]
    stored = project.workspace.fetch(target)
    fit = project.fit_prepared.result if with_fit else None
    made = export(project, target, fit=fit, form=form)
    path = save(project, made)
    if form == "script":
        finished = run_file(path)
    else:
        finished = run_code(notebook_code(made.text), project.root / "data")
    assert finished.returncode == 0, finished.stderr
    assert finished.stdout.strip() == "reproduced: the ResultDigest is " + result_digest(stored)


def test_the_script_runs_with_plain_python_and_no_input(project: Project) -> None:
    target, _ = _targets(project)["prepared_signal"]
    path = save(project, export(project, target))
    finished = subprocess.run(  # noqa: S603  the test's own interpreter on the file it wrote
        [sys.executable, str(path)],
        capture_output=True,
        text=True,
        check=False,
        stdin=subprocess.DEVNULL,
        cwd=project.root.parent,
        timeout=600,
    )
    assert finished.returncode == 0, finished.stderr


def test_the_notebook_code_runs_top_to_bottom_in_one_fresh_process(project: Project) -> None:
    target, _ = _targets(project)["modelled_result"]
    made = export(project, target, fit=project.fit_prepared.result, form="notebook")
    save(project, made)
    finished = run_code(notebook_code(made.text), project.root)
    assert finished.returncode == 0, finished.stderr


_RUN_CELLS = """
import json, sys
from IPython.core.interactiveshell import InteractiveShell
shell = InteractiveShell.instance()
for cell in json.load(open(sys.argv[1], encoding="utf-8"))["cells"]:
    if cell["cell_type"] == "code":
        shell.run_cell("".join(cell["source"])).raise_error()
"""


@pytest.mark.parametrize("flavour", ["api", "standalone"])
def test_the_notebook_runs_cell_by_cell_in_an_ipython_shell(
    project: Project, flavour: Flavour, tmp_path: Path
) -> None:
    """The shell of a Jupyter kernel runs each cell alone, in the notebook's folder, as nbconvert.

    This is not a run of `jupyter nbconvert --execute`, so it does not show that one works.
    """
    fitted = project.fit_raw
    target = content_hash(fitted.stored)
    path = save(
        project, export(project, target, fit=fitted.result, flavour=flavour, form="notebook")
    )
    finished = subprocess.run(  # noqa: S603  the test's own interpreter and runner
        [sys.executable, "-c", _RUN_CELLS, str(path)],
        capture_output=True,
        text=True,
        check=False,
        stdin=subprocess.DEVNULL,
        cwd=path.parent,
        env={**os.environ, "IPYTHONDIR": str(tmp_path)},
        timeout=600,
    )
    assert finished.returncode == 0, finished.stderr
    assert "reproduced: " in finished.stdout


def test_a_notebook_outside_its_project_exits_with_not_found(
    project: Project, tmp_path: Path
) -> None:
    target, _ = _targets(project)["raw_signal"]
    made = export(project, target, form="notebook")
    finished = run_code(notebook_code(made.text), tmp_path)
    assert finished.returncode == EXIT_NOT_FOUND
    assert "cannot find this notebook" in finished.stderr


def _standalone(project: Project) -> str:
    return export(
        project,
        content_hash(project.fit_raw.stored),
        fit=project.fit_raw.result,
        flavour="standalone",
    ).text


@pytest.mark.structural
def test_the_standalone_export_imports_only_numpy_scipy_and_the_standard_library(
    project: Project,
) -> None:
    tree = ast.parse(_standalone(project))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            modules.add(node.module.split(".")[0])
    assert modules
    assert all(name in {"numpy", "scipy"} or name in sys.stdlib_module_names for name in modules), (
        modules
    )
    calls = {
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert "least_squares" in calls


_REFUSE_SPECTRAFIT = """
import importlib.abc, runpy, sys
class Refuse(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name == "spectrafit" or name.startswith("spectrafit."):
            raise ImportError("spectrafit is refused in a standalone run")
        return None
sys.meta_path.insert(0, Refuse())
sys.argv = [sys.argv[1]]
runpy.run_path(sys.argv[0], run_name="__main__")
"""


def _run_refusing_spectrafit(
    path: Path, *, cwd: Path | None = None
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603  the test's own interpreter and runner
        [sys.executable, "-I", "-c", _REFUSE_SPECTRAFIT, str(path)],
        capture_output=True,
        text=True,
        check=False,
        cwd=cwd or path.parent,
        timeout=600,
    )


def test_the_standalone_export_runs_end_to_end_without_spectrafit(project: Project) -> None:
    made = export(
        project,
        content_hash(project.fit_raw.stored),
        fit=project.fit_raw.result,
        flavour="standalone",
    )
    path = save(project, made)
    finished = _run_refusing_spectrafit(path)
    assert finished.returncode == 0, finished.stderr
    assert "reproduced: the standalone fit agrees with the stored result" in finished.stdout
    for parameter in project.fit_raw.stored.parameters:
        assert parameter.name + ": standalone " in finished.stdout


def test_the_standalone_check_fails_without_the_solver(project: Project) -> None:
    text = _standalone(project)
    solver = text.index("FOUND = least_squares(")
    end = text.index("\n", solver)
    broken = text[:solver] + "FOUND = START" + text[end:]
    path = project.root / "longhand" / "no_solver.py"
    path.parent.mkdir(exist_ok=True)
    path.write_text(broken, encoding="utf-8")
    finished = run_file(path)
    assert finished.returncode == EXIT_DIGEST_DIFFERS
    assert "standard uncertainties" in finished.stderr


def test_the_standalone_check_fails_when_the_stored_rss_differs(project: Project) -> None:
    text = _standalone(project)
    rss = repr(project.fit_raw.result.outcome.rss)
    broken = text.replace("STORED_RSS = " + rss, "STORED_RSS = " + repr(1.01 * float(rss)))
    assert broken != text
    path = project.root / "longhand" / "other_rss.py"
    path.parent.mkdir(exist_ok=True)
    path.write_text(broken, encoding="utf-8")
    finished = run_file(path)
    assert finished.returncode == EXIT_DIGEST_DIFFERS
    assert "residual sum of squares" in finished.stderr


def test_the_standalone_notebook_runs_without_spectrafit(project: Project) -> None:
    made = export(
        project,
        content_hash(project.fit_raw.stored),
        fit=project.fit_raw.result,
        flavour="standalone",
        form="notebook",
    )
    save(project, made)
    runner = project.root / "longhand" / "run_cells.py"
    runner.write_text(notebook_code(made.text), encoding="utf-8")
    finished = _run_refusing_spectrafit(runner, cwd=project.root / "data")
    assert finished.returncode == 0, finished.stderr
    assert "reproduced: the standalone fit agrees with the stored result" in finished.stdout


def test_a_standalone_raw_signal_export_checks_its_arrays(project: Project) -> None:
    made = export(project, content_hash(project.raw), flavour="standalone")
    path = save(project, made)
    assert _run_refusing_spectrafit(path).returncode == 0


def test_the_standalone_flavour_refuses_a_preparation_step(project: Project) -> None:
    with pytest.raises(LonghandRefusedError, match="no NumPy rendition of preparation steps"):
        export(project, content_hash(project.prepared), flavour="standalone")
    with pytest.raises(LonghandRefusedError, match="no NumPy rendition of preparation steps"):
        export(
            project,
            content_hash(project.fit_prepared.stored),
            fit=project.fit_prepared.result,
            flavour="standalone",
        )
    assert "standalone" in STANDALONE_STEP_REFUSAL


def _raw_plan(project: Project) -> LonghandPlan:
    return plan_longhand(
        content_hash(project.fit_raw.stored),
        project=project.project,
        workspace=project.workspace,
        ledger=project.ledger,
        sources=project.sources,
        fit=project.fit_raw.result,
    )


_JSON = TypeAdapter(dict[str, JsonValue])


def _json(model: BaseModel) -> dict[str, JsonValue]:
    return _JSON.validate_json(model.model_dump_json())


def _changed(plan: LonghandPlan, **fields: JsonValue) -> LonghandPlan:
    data: dict[str, JsonValue] = _json(plan)
    data.update(fields)
    return LonghandPlan.model_validate(data)


def _with_options(plan: LonghandPlan, *, signal: int = 0, **options: JsonValue) -> LonghandPlan:
    entry = plan.inputs[0]
    given: dict[str, JsonValue] = _json(entry.options)
    given.update(options)
    rebuilt: dict[str, JsonValue] = _json(entry)
    rebuilt.update({"options": given, "signal": signal})
    return _changed(plan, inputs=[rebuilt])


def _with_model(plan: LonghandPlan, model: FitModel) -> LonghandPlan:
    assert plan.fit is not None
    fit: dict[str, JsonValue] = _json(plan.fit)
    fit["model"] = _json(model)
    return _changed(plan, fit=fit)


def _gaussians(second: GaussianPeak | TrueVoigtPeak) -> FitModel:
    spec = ParameterSpec(value=1.0)
    first = GaussianPeak(id="g", amplitude=spec, center=spec, sigma=spec)
    return FitModel(components=(first, second))


def test_the_standalone_flavour_refuses_a_true_voigt(project: Project) -> None:
    spec = ParameterSpec(value=1.0)
    voigt = TrueVoigtPeak(id="v", amplitude=spec, center=spec, sigma=spec, gamma=spec)
    plan = _with_model(_raw_plan(project), _gaussians(voigt))
    with pytest.raises(LonghandRefusedError, match="Faddeeva"):
        standalone_program(plan, form="script", file_name="v.py")


def test_the_standalone_flavour_refuses_a_tie_by_area(project: Project) -> None:
    spec = ParameterSpec(value=1.0)
    fixed = ParameterSpec(value=1.0, vary=False)
    model = _gaussians(GaussianPeak(id="h", amplitude=fixed, center=spec, sigma=fixed))
    tied = FitModel(
        components=model.components,
        ties=(AreaRatioTie(target_component="h", source_component="g", factor=0.5),),
    )
    with pytest.raises(LonghandRefusedError, match="tie by area"):
        standalone_program(_with_model(_raw_plan(project), tied), form="script", file_name="a.py")


def test_an_offset_tie_and_a_fixed_parameter_are_written_into_the_value_vector(
    project: Project,
) -> None:
    spec = ParameterSpec(value=1.0)
    first = GaussianPeak(
        id="g", amplitude=spec, center=spec, sigma=ParameterSpec(value=2.0, vary=False)
    )
    fixed = ParameterSpec(value=1.0, vary=False)
    second = GaussianPeak(id="h", amplitude=fixed, center=fixed, sigma=spec)
    model = FitModel(
        components=(first, second),
        ties=(
            OffsetTie(target=second.ref.center, source=first.ref.center, delta=1.5),
            RatioTie(target=second.ref.amplitude, source=first.ref.amplitude, factor=0.5),
        ),
    )
    plan = _with_model(_raw_plan(project), model)
    assert plan.fit is not None
    names = (
        qualified(first, "amplitude"),
        qualified(first, "center"),
        qualified(second, "sigma"),
    )
    stored: list[JsonValue] = [
        {"name": name, "value": 1.0, "sigma": 0.1, "unit": ""} for name in names
    ]
    fit: dict[str, JsonValue] = _json(plan.fit)
    fit["parameters"] = stored
    program = standalone_program(_changed(plan, fit=fit), form="script", file_name="t.py")
    text = render_program(program)
    assert "    return (p[0], p[1], 2.0, 0.5 * p[0] + 0.0, 1.0 * p[1] + 1.5, p[2])\n" in text


def test_the_standalone_flavour_refuses_a_varied_parameter_without_a_stored_sigma(
    project: Project,
) -> None:
    plan = _raw_plan(project)
    assert plan.fit is not None
    fit: dict[str, JsonValue] = _json(plan.fit)
    fit["parameters"] = [
        {"name": parameter.name, "value": parameter.value, "sigma": None, "unit": ""}
        for parameter in plan.fit.parameters
    ]
    with pytest.raises(LonghandRefusedError, match="no stored standard uncertainty"):
        standalone_program(_changed(plan, fit=fit), form="script", file_name="s.py")


def test_the_standalone_flavour_refuses_a_weighted_fit_and_unsupported_read_options(
    project: Project,
) -> None:
    plan = _raw_plan(project)
    raws: list[JsonValue] = [{"arrays_sha256": plan.raws[0].arrays_sha256, "has_sigma": True}]
    with pytest.raises(LonghandRefusedError, match="weighted fit"):
        standalone_program(_changed(plan, raws=raws), form="script", file_name="w.py")
    rows = _with_options(plan, orientation="rows")
    with pytest.raises(LonghandRefusedError, match="read option orientation"):
        standalone_program(rows, form="script", file_name="r.py")
    declared = _with_options(
        plan, static_subtraction={"method": "shirley", "program": "Quillfit", "version": "2.3"}
    )
    with pytest.raises(LonghandRefusedError, match="read option static_subtraction"):
        standalone_program(declared, form="script", file_name="s.py")
    two: list[JsonValue] = [_json(plan.inputs[0]), _json(plan.inputs[0])]
    with pytest.raises(LonghandRefusedError, match="one raw signal"):
        standalone_program(_changed(plan, inputs=two), form="script", file_name="d.py")


def test_the_standalone_reader_finds_the_value_column_of_the_options(project: Project) -> None:
    plan = _raw_plan(project)
    table: dict[str, JsonValue] = {"delimiter": ","}
    moved = _with_options(plan, axis_index=1, value_indices=None, table=table)
    text = render_program(standalone_program(moved, form="script", file_name="c.py"))
    assert "x_1 = table_1[:, 1]" in text
    assert "y_1 = table_1[:, 0]" in text
    assert "row.split(',')" in text
    later = _with_options(plan, axis_index=0, value_indices=[3, 2], signal=1)
    text = render_program(standalone_program(later, form="script", file_name="c.py"))
    assert "y_1 = table_1[:, 2]" in text


def test_a_fit_target_needs_its_fit_and_an_excluded_type_is_refused(project: Project) -> None:
    with pytest.raises(LonghandRefusedError, match="`model` is missing"):
        export(project, content_hash(project.fit_raw.stored))
    with pytest.raises(LonghandRefusedError, match="not stored"):
        export(project, "sha256:" + "9" * 64)


def test_a_flagged_raw_signal_and_a_log_document_are_refused(tmp_path: Path) -> None:
    project = make_project(tmp_path)
    flag = RunFlag(
        code="raw_not_stored_when_read", content_id=content_hash(project.raw), message="planted"
    )
    project.ledger.append(
        RunEntry(run_id=new_run_id(), status="broken_lineage", reason="planted", flags=(flag,))
    )
    with pytest.raises(LonghandRefusedError, match="run ledger flag"):
        export(project, content_hash(project.raw))
    note = Annotation(
        target=content_hash(project.raw),
        author="test",
        created=datetime(2026, 11, 29, tzinfo=UTC),
        text="a note",
    )
    store = project.workspace.store
    assert store is not None
    store.put(note)
    with pytest.raises(LonghandRefusedError, match="a log document, not a result"):
        export(project, content_hash(note))


def test_a_fit_result_that_is_not_the_stored_one_is_refused(project: Project) -> None:
    with pytest.raises(
        LonghandRefusedError, match="not the one the stored result was made from"
    ) as refused:
        export(project, content_hash(project.fit_prepared.stored), fit=project.fit_raw.result)
    assert "with the same model and settings" in str(refused.value)


def test_a_source_whose_options_do_not_read_is_skipped(project: Project) -> None:
    bad = ColumnsSource(
        file=project.sources[0].file,
        options=OPTIONS.model_validate({**_json(OPTIONS), "axis_index": 7}),
    )
    with pytest.raises(LonghandRefusedError, match="no given file reads"):
        export_longhand(
            content_hash(project.raw),
            flavour="api",
            form="script",
            project=project.project,
            workspace=project.workspace,
            ledger=project.ledger,
            sources=(bad,),
        )


def test_a_plan_whose_parts_do_not_fit_together_is_refused(project: Project) -> None:
    plan = _raw_plan(project)
    with pytest.raises(LonghandRefusedError, match="has no fit"):
        api_program(_changed(plan, fit=None), form="script", file_name="f.py")
    with pytest.raises(LonghandRefusedError, match="not one of the raw signals"):
        api_program(_changed(plan, fitted="sha256:" + "1" * 64), form="script", file_name="f.py")
    with pytest.raises(LonghandRefusedError, match="no NumPy rendition of preparation steps"):
        standalone_program(
            _changed(plan, kind="prepared_signal", fit=None, fitted=None),
            form="script",
            file_name="p.py",
        )
    assert plan.fit is not None
    fit = _json(plan.fit)
    fit["parameters"] = [{"name": "other_c", "value": 1.0, "sigma": 0.1, "unit": ""}]
    with pytest.raises(LonghandRefusedError, match="has no parameter"):
        standalone_program(_changed(plan, fit=fit), form="script", file_name="m.py")


def test_a_target_whose_lineage_is_broken_is_refused(project: Project, tmp_path: Path) -> None:
    store = project.workspace.store
    assert store is not None
    workspace = Workspace(store=store, plans=PlanStore(root=tmp_path / "no_plans"))
    with pytest.raises(LonghandRefusedError, match="cannot be rebuilt"):
        export_longhand(
            content_hash(project.prepared),
            flavour="api",
            form="script",
            project=project.project,
            workspace=workspace,
            ledger=project.ledger,
            sources=project.sources,
        )


@pytest.mark.structural
def test_the_standalone_fit_states_every_limit_of_its_solver(project: Project) -> None:
    (solver,) = [
        node
        for node in ast.walk(ast.parse(_standalone(project)))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "least_squares"
    ]
    given = {word.arg: word.value for word in solver.keywords}
    limits = {name: ast.literal_eval(given[name]) for name in ("xtol", "ftol", "gtol")}
    assert limits == {"xtol": 1e-15, "ftol": 1e-15, "gtol": 1e-15}
