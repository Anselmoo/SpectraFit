"""Porcelain by default, the output model's JSON with ``--json``, no ANSI.

A command of a Step that names no stored document runs without a project, so it can be driven
end to end here: ``fit apply-patch``, ``model expression-check``, ``report build-report``,
``report simulate``, ``report synthetic-scenario``, ``project propose-code`` and
``project discard-proposal``, which all run unbound and exit 0.
`COMMANDS` lists them by name; `test_every_registered_step_is_either_driven_here_or_needs_a_project`
fails when a new Step outside the prepare unit is sorted into neither list, or a prepare step names
no stored signal, so the set cannot silently fall behind the registry. `sf read read` and
`sf read explain-hdf5` name a file, not a stored document, and refuse unbound with exit 78; the
six Steps that name a stored document join when a project is bound by their
command.
"""

import json
import re
from collections.abc import Callable
from typing import ClassVar, Final, override

import jsonschema
import numpy as np
import pytest
from pydantic import BaseModel
from tests.report_fit import UNITS, gaussian_request

from spectrafit.cli import _exit_codes as codes
from spectrafit.cli import app, build_cli, run_cli
from spectrafit.fitting.seed import propose
from spectrafit.fitting.seed_step import ApplyPatch
from spectrafit.model.components import ConstantBackground, FitModel, ParameterSpec
from spectrafit.model.expression_check import ExpressionCheckStep
from spectrafit.project.agent_actions import ProposeAction, RejectAction
from spectrafit.project.proposals import DiscardProposal, ProposeCode
from spectrafit.project.recipe import input_fields
from spectrafit.report.build_step import ParameterUnit, ReportBuild
from spectrafit.report.synthetic_steps import Simulate, SyntheticScenario
from spectrafit.steps import Door, FetchDocument, Step, Unit, registered_steps
from spectrafit.synthetic.spec import AxisGrid, GaussianNoise, SyntheticSpec

HASH: Final = re.compile(r"sha256:[0-9a-f]{64}")
ULID: Final = re.compile(r"\b[0-9A-HJKMNP-TV-Z]{26}\b")

NO_DOCUMENT: Final = (
    "apply_patch",
    "expression_check",
    "build_report",
    "propose_code",
    "discard_proposal",
    "propose_action",
    "reject_action",
    "simulate",
    "synthetic_scenario",
)
"""The Steps this file drives: no stored document, no project, no file."""
NEEDS_A_PROJECT: Final = frozenset(
    {
        "audit_consistency",
        "close_report",
        "new_collection",
        "commit",
        "dataset_revisions",
        "explain_hdf5",
        "export_longhand",
        "find_documents",
        "fit",
        "joint",
        "list_claims",
        "list_collections",
        "move_member",
        "new_claim",
        "read",
        "recipe_export",
        "recipe_show",
        "replay",
        "result",
        "run_states",
        "save_synthetic",
        "seed_peaks",
        "select_claim",
        "session_export",
        "show_snapshot",
        "snapshot",
        "supersede",
        "undo",
        "verify",
        "watch_poll_once",
        "write_report",
    }
)
"""Every other registered Step outside the prepare unit.

Each names a stored document, a proposal or a file of a project. The prepare steps are not listed:
`test_every_registered_step_is_either_driven_here_or_needs_a_project` reads them from the registry.

``recipe_show`` and ``recipe_export`` read the lineage of a result through the bound session's
fetch and refuse unbound with exit 78 (`test_the_recipe_views_refuse_unbound_with_the_setup_code`).
``save_synthetic`` writes a record file into the project and ``verify`` reads the project's
records; neither names a stored document (`tests/test_cli_verify.py` drives both). ``undo`` reads
the operation log (`tests/test_undo.py` drives it). ``read`` and ``explain_hdf5`` name a
file of the project, not a stored document.
"""


def _patches() -> str:
    x = np.linspace(0.0, 100.0, 1001)
    y = 5.0 + 80.0 * np.exp(-0.5 * ((x - 30.0) / 3.0) ** 2)
    found = propose(x, y).patches
    assert found
    return json.dumps([patch.model_dump(mode="json") for patch in found])


def _apply_patch() -> tuple[list[str], Step]:
    patches = _patches()
    return ["fit", "apply-patch", "--patches", patches], ApplyPatch.model_validate(
        {"patches": json.loads(patches)}
    )


def _expression_check() -> tuple[list[str], Step]:
    return (
        ["model", "expression-check", "--expression", "a + b * c"],
        ExpressionCheckStep(expression="a + b * c"),
    )


def _build_report() -> tuple[list[str], Step]:
    request = gaussian_request()
    units = tuple(ParameterUnit(name=name, unit=unit) for name, unit in UNITS.items())
    args = [
        "report",
        "build-report",
        "--request",
        request.model_dump_json(),
        "--title",
        "t",
        "--units",
        json.dumps([unit.model_dump(mode="json") for unit in units]),
    ]
    return args, ReportBuild(request=request, title="t", units=units)


def _propose_code() -> tuple[list[str], Step]:
    code, kind = "x = 1\n", "probe_reader"
    return (
        ["project", "propose-code", "--code", code, "--missing-kind", kind],
        ProposeCode(code=code, missing_kind=kind),
    )


def _simulate() -> tuple[list[str], Step]:
    spec = SyntheticSpec(
        axis=AxisGrid(lo=0.0, hi=1.0, n=5, unit="eV"),
        model=FitModel(components=(ConstantBackground(id="c", c=ParameterSpec(value=2.0)),)),
        noise=GaussianNoise(sigma=0.1),
        seed=7,
        value_unit="a.u.",
    )
    return ["report", "simulate", "--spec", spec.model_dump_json()], Simulate(spec=spec)


def _synthetic_scenario() -> tuple[list[str], Step]:
    return (
        ["report", "synthetic-scenario", "--name", "G1", "--replicate", "0"],
        SyntheticScenario(name="G1", replicate=0),
    )


def _discard_proposal() -> tuple[list[str], Step]:
    proposal_id = "ab" * 32
    return (
        ["project", "discard-proposal", "--proposal-id", proposal_id],
        DiscardProposal(proposal_id=proposal_id),
    )


def _propose_action() -> tuple[list[str], Step]:
    step = ProposeAction(
        action="expression_check",
        parameters_json='{"expression": "a"}',
        rationale="why",
        predicted_outcome="what",
    )
    args = ["project", "propose-action", "--action", step.action]
    args += ["--parameters-json", step.parameters_json, "--rationale", "why"]
    return [*args, "--predicted-outcome", "what"], step


def _reject_action() -> tuple[list[str], Step]:
    return ["project", "reject-action", "--proposal-id", "1"], RejectAction(proposal_id=1)


COMMANDS: Final[dict[str, Callable[[], tuple[list[str], Step]]]] = {
    "apply_patch": _apply_patch,
    "expression_check": _expression_check,
    "build_report": _build_report,
    "propose_code": _propose_code,
    "discard_proposal": _discard_proposal,
    "propose_action": _propose_action,
    "reject_action": _reject_action,
    "simulate": _simulate,
    "synthetic_scenario": _synthetic_scenario,
}
"""Per Step name: the command line and the same Step built for the library call."""


@pytest.fixture(autouse=True)
def plain_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Start every test with no colour variable set, whatever the developer's shell has."""
    for name in ("NO_COLOR", "TERM", "COLORTERM"):
        monkeypatch.delenv(name, raising=False)


def _run(capsys: pytest.CaptureFixture[str], args: list[str], *flags: str) -> tuple[int, str, str]:
    code = run_cli(app, [*args, *flags])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def _shows_an_identifier(text: str) -> bool:
    return HASH.search(text) is not None or ULID.search(text) is not None


def _output_model(name: str) -> type[BaseModel]:
    return next(step.output_model for step in registered_steps() if step.kind == name)


@pytest.mark.structural
def test_the_driven_steps_are_every_step_without_a_stored_document_input_but_read() -> None:
    by_name = {step.kind: step for step in registered_steps()}
    assert set(NO_DOCUMENT) == set(COMMANDS)
    assert {"apply_patch", "expression_check", "build_report"} <= set(NO_DOCUMENT)
    without = {kind for kind, step in by_name.items() if input_fields(step) == {}}
    assert without == {
        *NO_DOCUMENT,
        "read",
        "explain_hdf5",
        "run_states",
        "save_synthetic",
        "session_export",
        "undo",
        "verify",
        "list_claims",
        "list_collections",
        "find_documents",
        "show_snapshot",
        "watch_poll_once",
        "result",
        "write_report",
    }


@pytest.mark.parametrize(
    "args",
    [["recipe", "show"], ["recipe", "export", "--to", "python"]],
    ids=["show", "export"],
)
def test_the_recipe_views_refuse_unbound_with_the_setup_code(
    capsys: pytest.CaptureFixture[str], args: list[str]
) -> None:
    code, out, err = _run(capsys, [*args, "--target", "sha256:" + "ab" * 32])
    assert (code, out) == (codes.SETUP, "")
    assert "a recipe is read only from a result of a bound project" in err


def test_the_step_that_names_a_file_refuses_unbound_with_the_setup_code(
    capsys: pytest.CaptureFixture[str],
) -> None:
    options = (
        '{"table": {"delimiter": ",", "header_rows": 1}, "axis_unit": "eV", "value_unit": "a"}'
    )
    code, out, err = _run(capsys, ["read", "read", "--path", "a.csv", "--options", options])
    assert (code, out) == (codes.SETUP, "")
    assert "no project is bound" in err


@pytest.mark.structural
def test_every_registered_step_is_either_driven_here_or_needs_a_project() -> None:
    """The prepare steps are not listed: each one names a stored signal, which is checked here."""
    prepare = {step.kind: step for step in registered_steps() if step.unit == "prepare"}
    assert len(prepare) >= 9
    assert all(input_fields(step) for step in prepare.values())
    registered = {step.kind for step in registered_steps()}
    assert registered == set(NO_DOCUMENT) | NEEDS_A_PROJECT | set(prepare)
    assert not set(prepare) & (set(NO_DOCUMENT) | NEEDS_A_PROJECT)
    assert not set(NO_DOCUMENT) & NEEDS_A_PROJECT


@pytest.mark.parametrize("name", NO_DOCUMENT)
def test_json_is_the_output_model_json_of_the_library_call_and_fits_its_schema(
    capsys: pytest.CaptureFixture[str], name: str
) -> None:
    args, step = COMMANDS[name]()
    code, out, err = _run(capsys, args, "--json")
    assert (code, err) == (codes.OK, "")
    assert out == step.run(door="cli").model_dump_json() + "\n"
    shown = json.loads(out)
    assert shown.pop("door", None) in (None, {"door": "cli"})
    plain = json.loads(step.run().model_dump_json())
    plain.pop("door", None)
    assert shown == plain
    schema = _output_model(name).model_json_schema(mode="serialization")
    jsonschema.validate(json.loads(out), schema)


@pytest.mark.parametrize("name", NO_DOCUMENT)
def test_porcelain_shows_neither_a_hash_nor_a_ulid(
    capsys: pytest.CaptureFixture[str], name: str
) -> None:
    args, _ = COMMANDS[name]()
    code, out, err = _run(capsys, args)
    assert (code, err) == (codes.OK, "")
    assert out.startswith(f"{args[0]} {args[1]}:")
    assert not _shows_an_identifier(out)


class _PlantedOutput(BaseModel):
    """The output of the planted Step; the porcelain line names this class."""


_PlantedUlid = type("ARZ3NDEKTSV4RRFFQ69G5FAVMN", (_PlantedOutput,), {})


class _PlantedStep(Step):
    unit: ClassVar[Unit] = "model"
    kind: ClassVar[str] = "planted_identifier"
    summary: ClassVar[str] = "Return an output whose class name is a ULID."
    output_model: ClassVar[type[BaseModel]] = _PlantedUlid

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> BaseModel:
        return _PlantedUlid()


def test_a_planted_identifier_in_the_porcelain_line_is_found(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = run_cli(build_cli([_PlantedStep]), ["model", "planted-identifier"])
    out = capsys.readouterr().out
    assert code == codes.OK
    assert "ARZ3NDEKTSV4RRFFQ69G5FAVMN" in out
    assert _shows_an_identifier(out)


@pytest.mark.parametrize("planted", ["sha256:" + "ab" * 32, "x 01ARZ3NDEKTSV4RRFFQ69G5FAV y"])
def test_the_pattern_finds_a_hash_and_a_ulid(planted: str) -> None:
    assert _shows_an_identifier(planted)
    assert not _shows_an_identifier("dry run (ExpressionReport), nothing was stored")
