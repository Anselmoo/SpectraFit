"""The Longhand emitter: a rule for every target kind and statement, code only as `ast`.

The target table covers every document type the project registry knows: each is a target kind or a
typed exclusion, and a new type without either fails. Every statement of the IR has an emitter rule,
every registered step kind has an `api` rule and a `standalone` rule or refusal, and every target
kind makes a program. The AST scan of every module of `spectrafit.report.longhand` finds no
f-string, no ``str.format`` call and no ``%`` on a string; a planted f-string is found. User text
with a newline, triple quotes and an ``import os`` stays one string constant, and the percent layout
splits into cells that each parse.
"""

import ast
import importlib
import json
import pkgutil
import typing
from pathlib import Path
from typing import ClassVar

import pytest
from pydantic import BaseModel
from tests.longhand_project import Project, export, make_project

import spectrafit.report.longhand as longhand_package
from spectrafit.fitting import FitSettings, LmSettings, TrfSettings
from spectrafit.project import REGISTRY
from spectrafit.project.hashing import content_hash
from spectrafit.report.longhand.emit import NOTEBOOK_MARK, emit_cell, literal, render
from spectrafit.report.longhand.ir import (
    CheckDigest,
    CheckInputs,
    CodeCell,
    FitAndRebuild,
    InputFile,
    ReadColumnsInput,
    RunStep,
    Statement,
    StepInput,
)
from spectrafit.report.longhand.layout import CODE_MARKER, MARKDOWN_MARKER, PROSE
from spectrafit.report.longhand.targets import (
    EXCLUDED_TYPES,
    TARGET_KINDS,
    StepRefusal,
    StepRule,
    step_rule,
    target_kind,
)
from spectrafit.report.verify import OutsideLocator
from spectrafit.steps import Step, Unit, registered_steps

PACKAGE_FOLDER = Path(longhand_package.__file__).parent
DIGEST = "sha256:" + "ab" * 32


@pytest.fixture(scope="module")
def project(tmp_path_factory: pytest.TempPathFactory) -> Project:
    return make_project(tmp_path_factory.mktemp("emitter"))


def _registered_types() -> set[str]:
    return {model.DOC_TYPE for model in REGISTRY.types()}


def test_every_registered_document_type_is_a_target_kind_or_a_typed_exclusion() -> None:
    covered = set(TARGET_KINDS) | set(EXCLUDED_TYPES)
    assert _registered_types() - covered == set()
    assert set(TARGET_KINDS) & set(EXCLUDED_TYPES) == set()
    assert all(reason for reason in EXCLUDED_TYPES.values())


def test_a_new_document_type_without_a_rule_is_missing() -> None:
    types = {*_registered_types(), "new_result"}
    missing = types - set(TARGET_KINDS) - set(EXCLUDED_TYPES)
    assert missing == {"new_result"}
    assert target_kind("new_result") is None
    assert [target_kind(kind) for kind in TARGET_KINDS] == list(TARGET_KINDS)


def test_every_target_kind_makes_a_program_in_both_forms(project: Project) -> None:
    targets = {
        "raw_signal": (content_hash(project.raw), None),
        "prepared_signal": (content_hash(project.prepared), None),
        "modelled_result": (
            content_hash(project.fit_prepared.stored),
            project.fit_prepared.result,
        ),
    }
    assert set(targets) == set(TARGET_KINDS)
    for target, fit in targets.values():
        for form in ("script", "notebook"):
            made = export(project, target, fit=fit, form=form)
            assert made.text


def test_every_registered_step_has_an_api_rule_and_a_standalone_refusal() -> None:
    for step_class in registered_steps():
        api = step_rule(step_class, "api")
        assert isinstance(api, StepRule), step_class.kind
        module = importlib.import_module(api.module)
        assert getattr(module, api.class_name) is step_class
        assert isinstance(step_rule(step_class, "standalone"), StepRefusal)


def _statement_kinds() -> set[type[BaseModel]]:
    union = typing.get_args(Statement.__value__)[0]
    return set(typing.get_args(union))


@pytest.mark.structural
def test_every_statement_kind_has_an_emitter_rule() -> None:
    source = (PACKAGE_FOLDER / "emit.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    dispatch = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "emit_statement"
    )
    matched = {
        pattern.cls.id
        for node in ast.walk(dispatch)
        if isinstance(node, ast.match_case)
        for pattern in [node.pattern]
        if isinstance(pattern, ast.MatchClass) and isinstance(pattern.cls, ast.Name)
    }
    assert {kind.__name__ for kind in _statement_kinds()} == matched


def _formatting(tree: ast.AST) -> list[str]:
    """Find every construct that builds text by formatting.

    Args:
        tree (ast.AST): A parsed module.

    Returns:
        list[str]: One entry per f-string, ``.format`` call or ``%`` with a string on the left.
    """
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.JoinedStr):
            found.append("f-string at line " + str(node.lineno))
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "format"
        ):
            found.append("format call at line " + str(node.lineno))
        elif (
            isinstance(node, ast.BinOp)
            and isinstance(node.op, ast.Mod)
            and isinstance(node.left, ast.Constant)
            and isinstance(node.left.value, str)
        ):
            found.append("percent formatting at line " + str(node.lineno))
    return found


@pytest.mark.structural
def test_no_module_of_the_longhand_package_formats_text() -> None:
    modules = sorted(PACKAGE_FOLDER.glob("*.py"))
    names = {info.name for info in pkgutil.iter_modules([str(PACKAGE_FOLDER)])}
    assert {path.stem for path in modules} - {"__init__"} == names
    for path in modules:
        assert _formatting(ast.parse(path.read_text(encoding="utf-8"))) == [], path.name


@pytest.mark.structural
@pytest.mark.parametrize(
    "planted",
    [
        "code = f'x = {value}'\n",
        "code = 'x = {}'.format(value)\n",
        "code = 'x = %s' % value\n",
    ],
    ids=["f-string", "format", "percent"],
)
def test_a_planted_text_template_is_found(planted: str) -> None:
    assert len(_formatting(ast.parse("value = 1\n" + planted))) == 1


def _user_text_cell(text: str) -> CodeCell:
    """Build a code cell whose every user-text field holds ``text``.

    Args:
        text (str): The user text.

    Returns:
        CodeCell: The cell.
    """
    hash_ = "sha256:" + "0" * 64
    return CodeCell(
        statements=(
            CheckInputs(
                inputs=(InputFile(locator=OutsideLocator(absolute="/data/" + text), sha256=hash_),),
            ),
            ReadColumnsInput(
                input=1,
                source_path=text,
                options={"axis_unit": text, "value_unit": "a.u."},
                signal=0,
                content_id=hash_,
            ),
            RunStep(
                index=1,
                module="spectrafit.prep.regrid",
                class_name="Regrid",
                parameters={"note": text},
                inputs=(StepInput(field="source", documents=("raw_1",), many=False),),
                content_id=hash_,
            ),
            FitAndRebuild(
                signal="signal_1",
                model={"components": [{"id": text}]},
                settings={"kind": "trf"},
                operation={"name": text, "digest": hash_},
                units={text: text},
                conditions=(),
            ),
            CheckDigest(document="result", expected=DIGEST),
        )
    )


@pytest.mark.parametrize(
    "settings",
    [
        LmSettings(iteration_limit=7),
        TrfSettings(convergence_tolerance=0.25),
    ],
    ids=lambda settings: settings.kind,
)
def test_the_fit_cell_builds_the_settings_of_the_recorded_solver(settings: FitSettings) -> None:
    """The import and the assignment of ``settings`` run as emitted and give the settings back."""
    statement = FitAndRebuild(
        signal="signal_1",
        model={"components": []},
        settings=settings.model_dump(mode="json"),
        operation={"name": "fit", "digest": DIGEST},
        units={},
        conditions=(),
    )
    cell = emit_cell(CodeCell(statements=(statement,)), form="script", target=DIGEST, ids={})
    wanted: list[ast.stmt] = [
        node
        for node in cell.body
        if isinstance(node, ast.ImportFrom)
        or (isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "settings")
    ]
    names: dict[str, object] = {}
    exec(compile(ast.Module(body=wanted, type_ignores=[]), "cell", "exec"), names)  # noqa: S102  # our own emitted code
    assert names["settings"] == settings


def _shape(tree: ast.AST) -> list[str]:
    return [type(node).__name__ for node in ast.walk(tree) if not isinstance(node, ast.Constant)]


@pytest.mark.structural
def test_user_text_stays_a_string_constant_in_every_field_that_carries_it() -> None:
    hostile = 'a\nimport os\n"""; os.system("x")  # %%\n# %% [markdown]'
    benign = "plain"
    made = render(emit_cell(_user_text_cell(hostile), form="script", target=DIGEST, ids={}))
    twin = render(emit_cell(_user_text_cell(benign), form="script", target=DIGEST, ids={}))
    assert _shape(ast.parse(made)) == _shape(ast.parse(twin))
    constants = [
        node.value
        for node in ast.walk(ast.parse(made))
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    ]
    assert sum(hostile in value for value in constants) >= 6
    assert all(not line.startswith(("import os", "# %%")) for line in made.splitlines())


@pytest.mark.structural
def test_the_percent_script_splits_into_cells_that_each_parse(project: Project) -> None:
    made = export(
        project, content_hash(project.fit_prepared.stored), fit=project.fit_prepared.result
    )
    cells: list[list[str]] = []
    for line in made.text.splitlines():
        if line in {CODE_MARKER, MARKDOWN_MARKER}:
            cells.append([line])
        else:
            cells[-1].append(line)
    code = [cell for cell in cells if cell[0] == CODE_MARKER]
    markdown = [cell for cell in cells if cell[0] == MARKDOWN_MARKER]
    assert len(code) >= 5
    assert markdown
    for cell in code:
        ast.parse("\n".join(cell[1:]))
    for cell in markdown:
        assert all(line == "" or line.startswith("#") for line in cell)
    assert made.text.isascii()


def test_every_code_cell_of_a_notebook_carries_the_target_and_markdown_is_fixed(
    project: Project,
) -> None:
    target = content_hash(project.prepared)
    made = export(project, target, form="notebook")
    notebook = json.loads(made.text)
    assert (notebook["nbformat"], notebook["nbformat_minor"]) == (4, 4)
    codes = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    assert codes
    assert all(cell["metadata"] == {NOTEBOOK_MARK: target} for cell in codes)
    assert all(cell["outputs"] == [] and cell["execution_count"] is None for cell in codes)
    prose = [
        "".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "markdown"
    ]
    fixed = {"\n".join(lines) for lines in PROSE.values()}
    assert prose
    assert all(text.rstrip("\n") in fixed for text in prose)


def test_the_export_is_the_same_bytes_every_time(project: Project) -> None:
    target = content_hash(project.fit_raw.stored)
    first = export(project, target, fit=project.fit_raw.result, flavour="standalone")
    second = export(project, target, fit=project.fit_raw.result, flavour="standalone")
    assert first == second
    assert first.sha256.startswith("sha256:")


def test_a_literal_must_be_finite() -> None:
    with pytest.raises(ValueError, match="finite"):
        literal(float("nan"))
    assert ast.literal_eval(ast.unparse(literal([1, 2.5, True, None, "a"]))) == [
        1,
        2.5,
        True,
        None,
        "a",
    ]


def test_a_step_class_not_at_module_level_is_refused_by_the_api_rule() -> None:
    def local() -> type[Step]:
        class Nested(Step):
            unit: ClassVar[Unit] = "report"
            kind: ClassVar[str] = "nested_step"
            summary: ClassVar[str] = "A test step."
            output_model: ClassVar[type[BaseModel]] = BaseModel

        return Nested

    refusal = step_rule(local(), "api")
    assert isinstance(refusal, StepRefusal)
    assert "module level" in refusal.reason
