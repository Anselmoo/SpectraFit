"""The exported files run through the commands a user types.

Each `.ipynb` of either flavour is executed by ``jupyter nbconvert --execute`` and each `.py`
by ``python file.py``, with no standard input. ``nbconvert`` and ``ipykernel`` are test
dependencies only. Two planted notebooks show that the runner reports a cell that asks for
input and a cell that exits with an error. The read options the `standalone` flavour has no
rendition of are each refused with a `LonghandRefusedError` that names the option.
"""

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Literal

import pytest
from pydantic import BaseModel, JsonValue, TypeAdapter
from tests.longhand_project import Project, export, make_project, save

from spectrafit.project.hashing import content_hash
from spectrafit.project.identities import result_digest
from spectrafit.report.longhand.export import LonghandText, plan_longhand
from spectrafit.report.longhand.ir import Flavour
from spectrafit.report.longhand.program import (
    LonghandPlan,
    LonghandRefusedError,
    standalone_program,
)

_REPRODUCED = "reproduced: the ResultDigest is "
_AGREES = "reproduced: the standalone fit agrees with the stored result"


class _Output(BaseModel):
    """A cell output as far as the test reads it."""

    output_type: str
    name: str | None = None
    text: str | tuple[str, ...] = ""


class _Cell(BaseModel):
    """An executed notebook cell as far as the test reads it."""

    cell_type: str
    execution_count: int | None = None
    outputs: tuple[_Output, ...] = ()


class _Executed(BaseModel):
    """An executed notebook as far as the test reads it."""

    cells: tuple[_Cell, ...]

    def stdout(self) -> str:
        """Join what the cells wrote to standard output.

        Returns:
            str: The text.
        """
        return "".join(
            "".join(output.text)
            for cell in self.cells
            for output in cell.outputs
            if output.name == "stdout"
        )


@pytest.fixture(scope="module")
def project(tmp_path_factory: pytest.TempPathFactory) -> Project:
    return make_project(tmp_path_factory.mktemp("longhand_notebook"))


def _nbconvert(notebook: Path, out: Path) -> subprocess.CompletedProcess[str]:
    """Run ``jupyter nbconvert --execute`` with no standard input.

    Jupyter's own folders lie under ``out``, so no kernel or setting of the user is read.

    Args:
        notebook (Path): The notebook.
        out (Path): A fresh folder for the executed copy and Jupyter's folders.

    Returns:
        subprocess.CompletedProcess[str]: The finished run.
    """
    environment = dict(os.environ)
    for name in ("JUPYTER_CONFIG_DIR", "JUPYTER_DATA_DIR", "JUPYTER_RUNTIME_DIR", "IPYTHONDIR"):
        environment[name] = str(out / name.lower())
    return subprocess.run(  # noqa: S603  the locked environment's jupyter on a file of this test
        [
            str(Path(sys.executable).with_name("jupyter")),
            "nbconvert",
            "--to",
            "notebook",
            "--execute",
            "--output",
            "executed",
            "--output-dir",
            str(out),
            str(notebook),
        ],
        capture_output=True,
        text=True,
        check=False,
        stdin=subprocess.DEVNULL,
        cwd=out,
        env=environment,
        timeout=600,
    )


def _python(path: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603  the test's own interpreter on the file it wrote
        [sys.executable, str(path)],
        capture_output=True,
        text=True,
        check=False,
        stdin=subprocess.DEVNULL,
        cwd=path.parent,
        timeout=600,
    )


type _Kind = Literal["raw_signal", "prepared_signal", "modelled_result"]

_CASES: tuple[tuple[Flavour, _Kind], ...] = (
    ("api", "raw_signal"),
    ("api", "prepared_signal"),
    ("api", "modelled_result"),
    ("standalone", "raw_signal"),
    ("standalone", "modelled_result"),
)


def _export(
    project: Project, flavour: Flavour, kind: _Kind, form: Literal["script", "notebook"]
) -> tuple[LonghandText, str]:
    """Export one target and say what a successful run of it prints.

    The `standalone` flavour takes the fit of the raw signal, since it refuses preparation
    steps.

    Args:
        project (Project): The project.
        flavour (Flavour): The flavour.
        kind (_Kind): The target kind.
        form (Literal['script', 'notebook']): The form.

    Returns:
        tuple[LonghandText, str]: The export and a text its run must print.
    """
    match kind:
        case "raw_signal":
            target, fit = content_hash(project.raw), None
        case "prepared_signal":
            target, fit = content_hash(project.prepared), None
        case "modelled_result":
            fitted = project.fit_prepared if flavour == "api" else project.fit_raw
            target, fit = content_hash(fitted.stored), fitted.result
    made = export(project, target, flavour=flavour, form=form, fit=fit)
    if flavour == "api":
        return made, _REPRODUCED + result_digest(project.workspace.fetch(target))
    return made, _AGREES if kind == "modelled_result" else ""


@pytest.mark.parametrize(("flavour", "kind"), _CASES)
def test_the_exported_script_runs_with_python_and_no_input(
    project: Project, flavour: Flavour, kind: _Kind
) -> None:
    made, printed = _export(project, flavour, kind, "script")
    finished = _python(save(project, made))
    assert finished.returncode == 0, finished.stderr
    assert printed in finished.stdout


@pytest.mark.parametrize(("flavour", "kind"), _CASES)
def test_the_exported_notebook_executes_with_nbconvert_and_no_input(
    project: Project, tmp_path: Path, flavour: Flavour, kind: _Kind
) -> None:
    made, printed = _export(project, flavour, kind, "notebook")
    finished = _nbconvert(save(project, made), tmp_path)
    assert finished.returncode == 0, finished.stderr
    executed = _Executed.model_validate_json((tmp_path / "executed.ipynb").read_bytes())
    ran = [cell for cell in executed.cells if cell.cell_type == "code"]
    assert ran
    assert all(cell.execution_count is not None for cell in ran)
    assert printed in executed.stdout()


@pytest.mark.parametrize(
    ("source", "reported"),
    [("input()", "StdinNotImplementedError"), ("import sys\nsys.exit(5)", "SystemExit")],
)
def test_nbconvert_reports_a_cell_that_asks_for_input_or_exits(
    tmp_path: Path, source: str, reported: str
) -> None:
    cell = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source,
    }
    notebook = tmp_path / "planted.ipynb"
    notebook.write_text(
        json.dumps({"cells": [cell], "metadata": {}, "nbformat": 4, "nbformat_minor": 4}),
        encoding="utf-8",
    )
    finished = _nbconvert(notebook, tmp_path)
    assert finished.returncode != 0
    assert reported in finished.stderr


_JSON = TypeAdapter(dict[str, JsonValue])


def _json(model: BaseModel) -> dict[str, JsonValue]:
    return _JSON.validate_json(model.model_dump_json())


def _read_with(plan: LonghandPlan, options: dict[str, JsonValue]) -> LonghandPlan:
    """Give the plan's one input other read options.

    Args:
        plan (LonghandPlan): The plan.
        options (dict[str, JsonValue]): The option fields that differ.

    Returns:
        LonghandPlan: The changed plan.
    """
    entry = _json(plan.inputs[0])
    entry["options"] = {**_json(plan.inputs[0].options), **options}
    return LonghandPlan.model_validate({**_json(plan), "inputs": [entry]})


@pytest.mark.parametrize(
    ("option", "options"),
    [
        ("table.decimal", {"table": {"delimiter": "whitespace", "decimal": ","}}),
        ("sigma_indices", {"value_indices": [1], "sigma_indices": [2]}),
        ("label_index", {"label_index": 2, "label_name": "temperature", "label_unit": "K"}),
        ("noise", {"noise": "counts"}),
    ],
)
def test_the_standalone_flavour_refuses_each_read_option_it_cannot_write(
    project: Project, option: str, options: dict[str, JsonValue]
) -> None:
    plan = plan_longhand(
        content_hash(project.fit_raw.stored),
        project=project.project,
        workspace=project.workspace,
        ledger=project.ledger,
        sources=project.sources,
        fit=project.fit_raw.result,
    )
    with pytest.raises(LonghandRefusedError, match="read option " + option.replace(".", r"\.")):
        standalone_program(_read_with(plan, options), form="script", file_name="o.py")
