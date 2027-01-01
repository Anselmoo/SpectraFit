"""Typed steps, the registry, plan hashes and the dry-run/commit flow."""

import importlib
import importlib.util
import pkgutil
import re
import sys
import typing
from importlib.machinery import ModuleSpec
from types import ModuleType
from typing import ClassVar, override

import pytest
from pydantic import BaseModel, ConfigDict, ValidationError
from tests.agent_proposals import committed, file_proposal
from tests.public_snapshot import pinned_step_kinds

import spectrafit
import spectrafit.steps
from spectrafit.model.expression_check import ExpressionCheckStep, ExpressionReport
from spectrafit.project.approval import (
    ApprovalDeniedError,
    ApprovalGate,
    HumanApproval,
    approval_from_token,
)
from spectrafit.project.hashing import plan_hash
from spectrafit.project.operations import CommitOutcome, ViewOnlyStepError, commit_step
from spectrafit.project.session import ProjectSession
from spectrafit.steps import (
    UNIT_PACKAGE,
    UNITS,
    Door,
    FetchDocument,
    Step,
    StepOutputError,
    Unit,
    output_annotation_problem,
    register_step,
    registered_steps,
    run_step,
)

pytestmark = []


def test_expression_check_runs_and_reports_names() -> None:
    report = ExpressionCheckStep(expression="a*exp(-x**2) + mu").run()
    assert isinstance(report, ExpressionReport)
    assert report.length == 17
    assert report.names == ("a", "exp", "mu", "x")


def test_expression_check_enforces_ascii_and_size_limit() -> None:
    with pytest.raises(ValidationError, match="plain ASCII"):
        ExpressionCheckStep(expression="σ*x")
    with pytest.raises(ValidationError):
        ExpressionCheckStep(expression="x" * 2001)
    with pytest.raises(ValidationError):
        ExpressionCheckStep(expression="")


def test_steps_forbid_unknown_fields_and_are_frozen() -> None:
    with pytest.raises(ValidationError):
        ExpressionCheckStep.model_validate({"expression": "x", "surprise": 1})
    step = ExpressionCheckStep(expression="x")
    with pytest.raises(ValidationError):
        step.expression = "y"  # ty: ignore[invalid-assignment]


def test_registry_finds_every_step_module_and_is_sorted() -> None:
    steps = registered_steps()
    assert ExpressionCheckStep in steps
    kinds = [step.kind for step in steps]
    assert kinds == sorted(kinds)
    assert len(kinds) == len(set(kinds))


def test_plan_hash_is_stable_and_depends_on_kind_and_params() -> None:
    a = ExpressionCheckStep(expression="x")
    assert plan_hash(a) == plan_hash(ExpressionCheckStep(expression="x"))
    assert plan_hash(a) != plan_hash(ExpressionCheckStep(expression="y"))
    assert re.fullmatch(r"sha256:[0-9a-f]{64}", plan_hash(a))


def test_step_base_run_must_be_overridden() -> None:
    class _Bare(Step):
        kind = "bare"
        summary = "A step without a run."
        output_model = BaseModel

    with pytest.raises(NotImplementedError):
        _Bare().run()


def _mcp(
    step: Step, project: ProjectSession, gate: ApprovalGate, token: str | None = None
) -> CommitOutcome:
    if token is None:
        file_proposal(project, step)
    return commit_step(
        step, approval=approval_from_token(token), project=project, gate=gate, door="mcp"
    )


def test_dry_run_returns_token_and_writes_nothing(mcp_project: ProjectSession) -> None:
    gate = ApprovalGate(agent_commits=True)
    outcome = _mcp(ExpressionCheckStep(expression="x"), mcp_project, gate)
    assert outcome.status == "dry_run"
    assert outcome.confirm_token is not None
    assert outcome.operation_id is None
    assert outcome.plan_hash == plan_hash(ExpressionCheckStep(expression="x"))
    assert committed(mcp_project) == ()


def test_commit_with_token_writes_one_operation_and_token_is_single_use(
    mcp_project: ProjectSession,
) -> None:
    gate = ApprovalGate(agent_commits=True)
    step = ExpressionCheckStep(expression="x")
    token = _mcp(step, mcp_project, gate).confirm_token
    done = _mcp(step, mcp_project, gate, token)
    assert done.status == "committed"
    assert done.operation_id == 2  # 1 is its proposal
    assert done.confirm_token is None
    (entry,) = committed(mcp_project)
    assert entry.origin == "agent"
    assert entry.kind == "expression_check"
    assert entry.plan_hash == done.plan_hash
    with pytest.raises(ApprovalDeniedError):
        _mcp(step, mcp_project, gate, token)
    assert len(committed(mcp_project)) == 1


def test_a_commit_through_the_python_api_is_human(mcp_project: ProjectSession) -> None:
    done = commit_step(
        ExpressionCheckStep(expression="x"),
        approval=HumanApproval(preview_digest=None),
        project=mcp_project,
        gate=None,
        door="library",
    )
    assert done.operation_id == 1
    (entry,) = committed(mcp_project)
    assert entry.origin == "human"


def test_token_of_plan_a_cannot_commit_plan_b(mcp_project: ProjectSession) -> None:
    gate = ApprovalGate(agent_commits=True)
    token = _mcp(ExpressionCheckStep(expression="a"), mcp_project, gate).confirm_token
    file_proposal(mcp_project, ExpressionCheckStep(expression="b"))
    with pytest.raises(ApprovalDeniedError) as refused:
        _mcp(ExpressionCheckStep(expression="b"), mcp_project, gate, token)
    assert refused.value.reason == "plan_mismatch"
    assert committed(mcp_project) == ()


def test_operation_ids_increase(mcp_project: ProjectSession) -> None:
    gate = ApprovalGate(agent_commits=True)
    ids: list[int | None] = []
    for expression in ("a", "b"):
        step = ExpressionCheckStep(expression=expression)
        token = _mcp(step, mcp_project, gate).confirm_token
        ids.append(_mcp(step, mcp_project, gate, token).operation_id)
    assert ids == [2, 4]  # 1 and 3 are the proposals


def test_a_step_is_not_view_only_by_default_and_a_view_only_step_cannot_be_committed(
    mcp_project: ProjectSession,
) -> None:
    class _Peek(Step):
        unit = "prepare"
        kind = "peek"
        summary = "Look, write nothing."
        output_model = BaseModel
        effect = "view"

    assert Step.view_only is False
    assert ExpressionCheckStep.view_only is False
    assert _Peek.view_only is True
    gate = ApprovalGate()
    for token in (None, "any-token"):
        with pytest.raises(ViewOnlyStepError) as refused:
            _mcp(_Peek(), mcp_project, gate, token)
        assert refused.value.next_step == "call its view tool, or commit a step that writes"
    assert committed(mcp_project) == ()


def test_a_step_that_sets_view_only_itself_is_refused() -> None:
    with pytest.raises(TypeError, match="set effect = 'view' instead"):

        class _Old(Step):
            kind = "old_style_view"
            summary = "Sets the derived flag."
            output_model = BaseModel
            view_only = True


def test_registering_a_kind_twice_is_refused() -> None:
    class _Twin(Step):
        kind = "expression_check"
        summary = "Duplicate of an existing kind."
        output_model = BaseModel

    registered_steps()
    with pytest.raises(ValueError, match="already registered"):
        register_step(_Twin)


# --- mutation-only cases


def test_dry_run_reports_the_token_lifetime_and_a_commit_does_not(
    mcp_project: ProjectSession,
) -> None:
    gate = ApprovalGate(agent_commits=True, ttl_seconds=42.0)
    step = ExpressionCheckStep(expression="x")
    dry = _mcp(step, mcp_project, gate)
    assert dry.expires_in_seconds == 42.0
    done = _mcp(step, mcp_project, gate, dry.confirm_token)
    assert done.expires_in_seconds is None


def test_a_registered_step_is_listed_and_stored_under_its_kind(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _Fresh(Step):
        kind = "fresh_kind_for_registry_test"
        summary = "A step registered inside a test."
        output_model = BaseModel

    monkeypatch.setattr("spectrafit.steps._REGISTRY", {s.kind: s for s in registered_steps()})
    assert register_step(_Fresh) is _Fresh
    assert _Fresh in registered_steps()


# --- units: every step belongs to one of the eight activity units


def test_units_are_the_eight_activity_units_in_order() -> None:
    assert UNITS == ("read", "prepare", "model", "fit", "assess", "show", "report", "project")
    assert set(UNITS) == set(typing.get_args(Unit.__value__))


def test_every_unit_has_a_package_and_prepare_lives_in_prep() -> None:
    renamed = {"prepare": "prep", "read": "reading", "fit": "fitting"}
    assert dict(UNIT_PACKAGE) == {unit: unit for unit in UNITS} | renamed


def test_every_registered_step_lives_in_its_units_package() -> None:
    steps = registered_steps()
    assert steps
    misplaced = [
        f"{step.__module__}.{step.__qualname__} ({step.unit})"
        for step in steps
        if not step.__module__.startswith(f"spectrafit.{UNIT_PACKAGE[step.unit]}.")
    ]
    assert misplaced == []


def test_expression_check_is_a_model_step() -> None:
    assert ExpressionCheckStep.unit == "model"
    assert ExpressionCheckStep.__module__ == "spectrafit.model.expression_check"


@pytest.mark.structural
def test_steps_package_holds_no_step_modules() -> None:
    modules = [info.name for info in pkgutil.iter_modules(spectrafit.steps.__path__)]
    assert modules == ["extras", "files", "options", "paths", "plugins"]
    for name in modules:
        module = importlib.import_module(f"spectrafit.steps.{name}")
        assert not [
            value
            for value in vars(module).values()
            if isinstance(value, type) and issubclass(value, Step) and value is not Step
        ]


def test_discovery_imports_the_unit_packages_afresh(monkeypatch: pytest.MonkeyPatch) -> None:
    # Forget every imported unit module and the registry, then discover from scratch.
    monkeypatch.setattr("spectrafit.steps._REGISTRY", {})
    for unit in UNITS:
        package = f"spectrafit.{UNIT_PACKAGE[unit]}"
        if hasattr(spectrafit, UNIT_PACKAGE[unit]):
            monkeypatch.setattr(
                spectrafit, UNIT_PACKAGE[unit], getattr(spectrafit, UNIT_PACKAGE[unit])
            )
        for name in [n for n in sys.modules if n == package or n.startswith(f"{package}.")]:
            monkeypatch.delitem(sys.modules, name)

    kinds = [step.kind for step in registered_steps()]

    assert len(kinds) >= 46
    assert kinds == pinned_step_kinds()
    assert "spectrafit.model.expression_check" in sys.modules
    assert "spectrafit.prep.time" in sys.modules
    assert "spectrafit.project.operations" in sys.modules


def test_a_unit_without_a_package_is_skipped_by_the_registry_walk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    before = registered_steps()
    missing = dict.fromkeys(UNITS, "no_such_unit_package")
    monkeypatch.setattr("spectrafit.steps.UNIT_PACKAGE", missing)
    assert registered_steps() == before


def test_run_step_returns_the_output_of_the_step_unchanged() -> None:
    step = ExpressionCheckStep(expression="a*x")
    made = run_step(step, ExpressionReport, None)
    assert made == step.run()
    assert made.names == ("a", "x")


class _DoorOut(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    door: Door


class _DoorEcho(Step):
    kind: ClassVar[str] = "door_echo_for_steps_test"
    summary: ClassVar[str] = "Return the door it was run from."
    output_model: ClassVar[type[BaseModel]] = _DoorOut

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "mcp") -> _DoorOut:
        return _DoorOut(door=door)


class _Other(Step):
    kind: ClassVar[str] = "returns_other_for_steps_test"
    summary: ClassVar[str] = "Return a model that is not its output model."
    output_model: ClassVar[type[BaseModel]] = _DoorOut

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> BaseModel:
        return ExpressionCheckStep(expression="x").run()


def test_run_step_without_a_door_runs_the_step_as_the_library() -> None:
    assert run_step(_DoorEcho(), _DoorOut, None).door == "library"


def test_a_wrong_output_type_names_the_next_step_in_full() -> None:
    with pytest.raises(StepOutputError) as caught:
        run_step(_DoorEcho(), ExpressionReport, None)
    assert str(caught.value) == (
        "door_echo_for_steps_test outputs _DoorOut, not ExpressionReport. "
        "Next step: pass the step class's output_model."
    )


def test_a_run_that_returns_another_type_names_the_next_step_in_full() -> None:
    with pytest.raises(StepOutputError) as caught:
        run_step(_Other(), _DoorOut, None)
    assert str(caught.value) == (
        "returns_other_for_steps_test returned ExpressionReport, not _DoorOut. "
        "Next step: make run return an instance of output_model."
    )


def test_a_run_annotated_with_another_type_is_named_with_its_output_model() -> None:
    assert output_annotation_problem(_Other) == (
        "the run of returns_other_for_steps_test returns <class 'pydantic.main.BaseModel'>, "
        "its output_model is _DoorOut"
    )


def test_a_unit_package_that_is_missing_does_not_stop_the_walk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_find_spec = importlib.util.find_spec
    real_import = importlib.import_module
    first = f"spectrafit.{UNIT_PACKAGE[UNITS[0]]}"
    imported: list[str] = []

    def find_spec(name: str) -> ModuleSpec | None:
        return None if name == first else real_find_spec(name)

    def import_module(name: str, package: str | None = None) -> ModuleType:
        imported.append(name)
        return real_import(name, package)

    monkeypatch.setattr(importlib.util, "find_spec", find_spec)
    monkeypatch.setattr(importlib, "import_module", import_module)
    registered_steps()
    assert not any(name.startswith(first + ".") for name in imported)
    assert any(name.startswith(f"spectrafit.{UNIT_PACKAGE[UNITS[-1]]}.") for name in imported)
