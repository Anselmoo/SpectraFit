"""A stored step stays readable: the parameters of every step kind have a baseline.

`StoredStep.parameters` and the lines of the operation log are open objects in the document
schemas, so without the baseline a renamed field of a step would pass every check and break the
reader.
"""

import gc
import operator
import shutil
from pathlib import Path
from typing import Annotated, ClassVar, Final, Literal, cast

import pytest
from pydantic import BaseModel, ConfigDict, Field, create_model

import tools.check_schemas as schema_check
from spectrafit.project.annotations import DecideQc
from spectrafit.steps import ABSENT_MEANS, Step
from tools.step_parameters import (
    DEFINITION,
    DEFINITIONS,
    FILE_NAME,
    Baseline,
    Renamed,
    breaking_changes,
    check_step_parameters,
    current_baseline,
    package_steps,
    parameters_schema,
)

SCHEMAS: Final = Path(__file__).resolve().parents[1] / "schemas"
_READER: Final = "spectrafit.project.tiers:renamed_solver_options"


class _Lm(BaseModel):
    """A solver.

    Attributes:
        solver (Literal['lm']): The tag.
        tolerance (float): A number.
    """

    model_config = ConfigDict(extra="forbid")

    solver: Literal["lm"] = "lm"
    tolerance: float = 0.5


class _Trf(BaseModel):
    """Another solver.

    Attributes:
        solver (Literal['trf']): The tag.
    """

    model_config = ConfigDict(extra="forbid")

    solver: Literal["trf"] = "trf"


class _LmKind(BaseModel):
    """`_Lm` with another name of its tag.

    Attributes:
        kind (Literal['lm']): The tag.
        tolerance (float): A number.
    """

    model_config = ConfigDict(extra="forbid")

    kind: Literal["lm"] = "lm"
    tolerance: float = 0.5


class _TrfKind(BaseModel):
    """`_Trf` with another name of its tag.

    Attributes:
        kind (Literal['trf']): The tag.
    """

    model_config = ConfigDict(extra="forbid")

    kind: Literal["trf"] = "trf"


class _Old(Step):
    """A step as a project stored it.

    Attributes:
        kind (ClassVar[str]): ``toy``.
        reason (str): A text.
        count (int): A number.
        note (str | None): An optional text, left out of the record when there is none.
        settings (_Lm | _Trf): A tagged union.
    """

    kind: ClassVar[str] = "toy"

    reason: str
    count: int = 1
    note: str | None = Field(default=None, exclude_if=operator.not_)
    settings: Annotated[_Lm | _Trf, Field(discriminator="solver")] = _Lm()


class _Retagged(Step):
    """`_Old` with the tag of its union renamed.

    Attributes:
        kind (ClassVar[str]): ``toy``.
        reason (str): A text.
        count (int): A number.
        note (str | None): An optional text.
        settings (_LmKind | _TrfKind): A tagged union.
    """

    kind: ClassVar[str] = "toy"

    reason: str
    count: int = 1
    note: str | None = Field(default=None, exclude_if=operator.not_)
    settings: Annotated[_LmKind | _TrfKind, Field(discriminator="kind")] = _LmKind()


def _renamed_field(step: type[Step], old: str, new: str, annotation: object = None) -> type[Step]:
    """Make the step class with one field renamed, removed or retyped.

    Args:
        step (type[Step]): The class.
        old (str): The field.
        new (str): Its new name; empty to remove it.
        annotation (object): Its new type; None keeps the type.

    Returns:
        type[Step]: A class with the same other fields.
    """
    fields = dict(step.model_fields)
    info = fields.pop(old)
    names: dict[str, object] = {n: f.annotation for n, f in fields.items()}
    values: dict[str, object] = {n: f for n, f in fields.items() if not f.is_required()}
    if new:
        names[new] = info.annotation if annotation is None else annotation
        if not info.is_required():
            values[new] = info
    typed = {"kind": ClassVar[str], **names}
    body = {"__module__": __name__, "__annotations__": typed, "kind": "toy", **values}
    return cast("type[Step]", type("_Changed", (Step,), body))


def _code(step: type[Step] | None, *, frozen: bool = True) -> Baseline:
    steps = {name: parameters_schema(one) for name, one in (("toy", step),) if one is not None}
    return Baseline(frozen=frozen, steps=steps)


def _written(folder: Path, step: type[Step], *, frozen: bool = True) -> None:
    folder.mkdir(exist_ok=True)
    (folder / FILE_NAME).write_bytes(_code(step, frozen=frozen).file_bytes())


@pytest.mark.parametrize(
    ("changed", "finding"),
    [
        (_renamed_field(_Old, "reason", "why"), "toy /properties/reason: property removed"),
        (_renamed_field(_Old, "note", "remark"), "toy /properties/note: property removed"),
        (_renamed_field(_Old, "note", ""), "toy /properties/note: property removed"),
        (_renamed_field(_Old, "count", "count", str), "type changed from integer to string"),
        (_renamed_field(_Old, "count", "count", Annotated[int, Field(ge=1)]), "minimum added"),
        (_Retagged, "solver: property removed"),
        (None, "toy: the step kind is gone"),
    ],
    ids=["renamed", "optional-renamed", "removed", "retyped", "narrowed", "nested", "kind-gone"],
)
def test_a_breaking_change_fails_in_the_check_and_in_write_once_frozen(
    tmp_path: Path, changed: type[Step] | None, finding: str
) -> None:
    _written(tmp_path, _Old)
    before = (tmp_path / FILE_NAME).read_bytes()
    for write in (False, True):
        lines = check_step_parameters(tmp_path, _code(changed), write=write)
        assert any(finding in line for line in lines), lines
        assert all("RENAMED" in line for line in lines)
    assert (tmp_path / FILE_NAME).read_bytes() == before


def test_a_draft_baseline_names_the_change_and_write_renews_it(tmp_path: Path) -> None:
    changed = _code(_renamed_field(_Old, "reason", "why"), frozen=False)
    _written(tmp_path, _Old, frozen=False)
    found = check_step_parameters(tmp_path, changed, write=False)
    assert any("poe schema-write" in line for line in found)
    assert check_step_parameters(tmp_path, changed, write=True) == ()
    assert check_step_parameters(tmp_path, changed, write=False) == ()


def test_the_first_version_of_beta_1_demands_the_frozen_baseline(tmp_path: Path) -> None:
    """The marker cannot forget the renewal: the draft fails as soon as the version says so."""
    _written(tmp_path, _Old, frozen=False)
    draft, frozen = _code(_Old, frozen=False), _code(_Old)
    assert check_step_parameters(tmp_path, draft, write=False) == ()
    assert check_step_parameters(tmp_path, frozen, write=False) == (
        f"{FILE_NAME}: out of date; run `uv run poe schema-write`",
    )
    assert check_step_parameters(tmp_path, frozen, write=True) == ()
    assert check_step_parameters(tmp_path, frozen, write=False) == ()
    assert check_step_parameters(tmp_path, draft, write=True) == ()
    assert check_step_parameters(tmp_path, frozen, write=False) == (), "it never thaws"


def test_a_new_field_silent_at_its_default_is_no_breaking_change_but_joins_the_frozen_baseline(
    tmp_path: Path,
) -> None:
    fewer = _renamed_field(_Old, "note", "")
    _written(tmp_path, fewer, frozen=False)
    assert check_step_parameters(tmp_path, _code(_Old, frozen=False), write=False) == ()
    _written(tmp_path, fewer)
    assert len(check_step_parameters(tmp_path, _code(_Old), write=False)) == 1
    assert check_step_parameters(tmp_path, _code(_Old), write=True) == ()
    assert check_step_parameters(tmp_path, _code(_Old), write=False) == ()
    assert check_step_parameters(tmp_path, _code(fewer), write=False) != ()


def _with_field(field: object) -> type[Step]:
    """Make `_Old` with an optional text field ``extra`` in the place of ``note``.

    Args:
        field (object): The default and what is left out of the record.

    Returns:
        type[Step]: The class.
    """
    kept = _renamed_field(_Old, "note", "")
    return create_model("_More", __base__=kept, extra=(str | None, field))


def _silent(default: str | None) -> object:
    return Field(default=default, exclude_if=lambda value: value == default)


def _declared(default: str | None, meaning: str | None) -> object:
    return Field(default=default, json_schema_extra={ABSENT_MEANS: meaning})


@pytest.mark.parametrize("default", [None, "a"])
def test_a_new_plain_field_that_names_its_default_is_not_breaking(
    tmp_path: Path, default: str | None
) -> None:
    fewer, more = _renamed_field(_Old, "note", ""), _with_field(_declared(default, default))
    _written(tmp_path, fewer)
    assert check_step_parameters(tmp_path, _code(more), write=True) == ()
    assert check_step_parameters(tmp_path, _code(more), write=False) == ()
    other = _with_field(_declared("b", default))
    assert check_step_parameters(tmp_path, _code(other), write=True) != ()


@pytest.mark.parametrize(
    "field",
    [
        Field(default=None),
        Field(default="a", exclude_if=operator.not_),
        Field(default_factory=str, exclude_if=lambda value: value != "a"),
        Field(default="a", json_schema_extra={ABSENT_MEANS: "b"}),
    ],
    ids=["says-nothing", "default-not-excluded", "factory", "says-another"],
)
def test_a_new_field_that_does_not_say_what_its_absence_means_is_breaking(
    tmp_path: Path, field: object
) -> None:
    """Otherwise a later version could give it another default and misread the steps before it."""
    fewer, more = _renamed_field(_Old, "note", ""), _with_field(field)
    said = "toy /properties/extra: optional property added that does not say what its absence means"
    _written(tmp_path, fewer)
    for write in (False, True):
        (line,) = check_step_parameters(tmp_path, _code(more), write=write)
        assert line.startswith(said)
    _written(tmp_path, fewer, frozen=False)
    draft = _code(more, frozen=False)
    assert check_step_parameters(tmp_path, draft, write=False) == (
        f"{said}; before 2.1.0b1 run `uv run poe schema-write`",
    )
    assert check_step_parameters(tmp_path, draft, write=True) == ()


@pytest.mark.parametrize(
    ("before", "after"),
    [
        (_silent(None), _silent("a")),
        (_silent(None), Field(default="a", exclude_if=operator.not_)),
        (_silent(None), Field(default=None)),
        (Field(default=None), _silent(None)),
        (_declared("a", "a"), _declared("b", "a")),
        (_declared("a", "a"), _declared("b", "b")),
        (_declared("a", "a"), Field(default="a")),
    ],
    ids=[
        "other-silence",
        "default-changed",
        "silence-lost",
        "silence-gained",
        "declared-default-changed",
        "declaration-changed",
        "declaration-lost",
    ],
)
def test_a_change_of_what_silence_means_is_breaking(before: object, after: object) -> None:
    old, new = ({"toy": parameters_schema(_with_field(field))} for field in (before, after))
    assert breaking_changes(old, old) == ()
    assert breaking_changes(old, new) == (
        "toy /properties/extra/absent-means: absent-means changed",
    )


def test_a_field_gained_inside_a_nested_model_is_judged_like_one_of_the_step() -> None:
    """The settings of a solver are the likely place of a new option."""

    def step(field: object) -> type[Step]:
        inner = _Lm if field is None else create_model("_More", __base__=_Lm, extra=(str, field))
        return _renamed_field(_Old, "count", "count", inner)

    fewer = {"toy": parameters_schema(step(None))}
    silent = {"toy": parameters_schema(step(_silent(None)))}
    spoken = {"toy": parameters_schema(step(Field(default=None)))}
    assert breaking_changes(fewer, silent) == ()
    (found,) = breaking_changes(fewer, spoken)
    assert found.startswith("toy /properties/count/properties/extra: optional property added that")


def test_a_missing_baseline_fails_until_it_is_written(tmp_path: Path) -> None:
    folder = tmp_path / "schemas"
    assert len(check_step_parameters(folder, _code(_Old), write=False)) == 1
    assert check_step_parameters(folder, _code(_Old), write=True) == ()
    assert (folder / FILE_NAME).read_bytes() == _code(_Old).file_bytes()


def test_a_changed_default_or_text_is_no_change() -> None:
    changed = _renamed_field(_Old, "count", "count", Annotated[int, Field(description="other")])
    changed.model_fields["count"].default = 7
    changed.model_rebuild(force=True)
    assert parameters_schema(changed) == parameters_schema(_Old)


def test_a_rename_with_its_row_passes_and_hides_no_other_change(tmp_path: Path) -> None:
    row = Renamed(kind="toy", old="/properties/count", new="number", reader=_READER)
    _written(tmp_path, _Old)
    renamed = _code(_renamed_field(_Old, "count", "number"))
    assert check_step_parameters(tmp_path, renamed, write=True, renamed=(row,)) == ()
    left = check_step_parameters(tmp_path, renamed, write=False, renamed=(row,))
    assert left == (), "the row stays after the renewal"
    old = _code(_Old).steps
    retyped = _code(_renamed_field(_Old, "count", "number", str)).steps
    assert [text for text in breaking_changes(old, retyped, (row,)) if "/number" in text]
    other = _code(_renamed_field(_Old, "note", "")).steps
    assert [text for text in breaking_changes(old, other, (row,)) if "/note" in text]


def test_the_renamed_tag_of_a_union_needs_a_row_per_branch() -> None:
    old, new = {"toy": parameters_schema(_Old)}, {"toy": parameters_schema(_Retagged)}
    lm, trf = (
        Renamed(kind="toy", old=f"/$defs/{n}/properties/solver", new="kind", reader=_READER)
        for n in ("_Lm", "_Trf")
    )
    assert breaking_changes(old, new, (lm, trf)) == ()
    assert breaking_changes(old, new, (lm,)) != ()


def test_a_renamed_kind_passes_with_its_row() -> None:
    schema = parameters_schema(_Old)
    row = Renamed(kind="toy", old="", new="game", reader=_READER)
    assert breaking_changes({"toy": schema}, {"game": schema}, (row,)) == ()
    assert breaking_changes({"toy": schema}, {"game": schema}, ()) == (
        "toy: the step kind is gone",
    )


@pytest.mark.parametrize("reader", ["spectrafit.project.tiers:gone", "no.such.module:f"])
def test_a_row_without_a_reader_is_refused(tmp_path: Path, reader: str) -> None:
    row = Renamed(kind="toy", old="/properties/count", new="number", reader=reader)
    assert check_step_parameters(tmp_path, _code(_Old), write=True, renamed=(row,)) == (
        f"toy /properties/count: the reader {reader} does not exist",
    )
    assert not (tmp_path / FILE_NAME).exists()


def test_a_baseline_rewritten_by_hand_fails_against_the_merge_base(tmp_path: Path) -> None:
    changed = _renamed_field(_Old, "reason", "why")
    base, own, draft = (tmp_path / name for name in ("base", "own", "draft"))
    _written(base, _Old)
    _written(own, changed)
    _written(draft, _Old, frozen=False)
    now = _code(changed)
    assert check_step_parameters(own, now, write=False) == ()
    assert any("/reason" in t for t in check_step_parameters(own, now, write=False, base=base))
    assert check_step_parameters(own, now, write=False, base=draft) == (), "a draft binds nobody"
    assert check_step_parameters(own, now, write=False, base=tmp_path) == (), "no file, no baseline"


@pytest.mark.parametrize("text", ["", "[]", '{"frozen": 1, "steps": {}}', '{"steps": {}}'])
def test_a_damaged_baseline_fails_and_is_never_overwritten(tmp_path: Path, text: str) -> None:
    (tmp_path / FILE_NAME).write_text(text, encoding="utf-8")
    for write in (False, True):
        assert check_step_parameters(tmp_path, _code(_Old), write=write) == (
            f"{FILE_NAME} is no baseline of step parameters",
        )
    assert (tmp_path / FILE_NAME).read_text(encoding="utf-8") == text


def test_the_repository_has_a_baseline_of_every_registered_and_recorded_step() -> None:
    baseline = Baseline.model_validate_json((SCHEMAS / FILE_NAME).read_bytes())
    steps = package_steps()
    definitions = {f"{name}{DEFINITION}" for name in DEFINITIONS}
    assert definitions <= baseline.steps.keys() <= steps.keys() | definitions
    assert {"fit", "propose_action", "propose_action:recorded"} <= baseline.steps.keys()
    assert {"decide_qc:recorded", "withdraw_qc:recorded"} <= baseline.steps.keys()
    assert steps["decide_qc:recorded"] is DecideQc
    assert baseline.file_bytes() == (SCHEMAS / FILE_NAME).read_bytes()
    now = current_baseline(frozen=schema_check.package_is_frozen())
    assert check_step_parameters(SCHEMAS, now, write=False) == ()


def _twin(name: str) -> type[Step]:
    """Make a second class of the kind of `DecideQc` in the module of `DecideQc`.

    Args:
        name (str): The name of the class.

    Returns:
        type[Step]: The class.
    """
    body = {"__module__": DecideQc.__module__, "__annotations__": {"kind": ClassVar[str]}}
    return cast("type[Step]", type(name, (Step,), {**body, "kind": DecideQc.kind}))


@pytest.mark.structural
def test_a_class_of_an_earlier_import_of_its_module_is_no_step_of_the_package() -> None:
    """A test that imports the package afresh leaves such classes behind, in any order of tests."""
    before = package_steps()
    left_over = _twin(DecideQc.__name__)
    assert left_over in Step.__subclasses__()
    assert package_steps() == before
    del left_over
    gc.collect()


@pytest.mark.structural
def test_two_recorded_steps_of_one_kind_are_refused() -> None:
    other = _twin("DecideQcAgain")
    with pytest.raises(ValueError, match="two recorded steps have the kind decide_qc"):
        package_steps()
    del other
    gc.collect()
    assert package_steps()["decide_qc:recorded"] is DecideQc


def test_check_schemas_fails_on_a_changed_step_of_the_project(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The planted change: `DecideQc.reason` under another name."""
    folder = tmp_path / "schemas"
    shutil.copytree(SCHEMAS, folder)
    argv = ["--dir", str(folder)]
    assert schema_check.main(argv) == 0, capsys.readouterr().out
    changed = _renamed_field(DecideQc, "reason", "why")
    monkeypatch.setattr(
        "tools.step_parameters.package_steps",
        lambda: {**package_steps(), "decide_qc:recorded": changed},
    )
    assert schema_check.main(argv) == 1
    assert "decide_qc:recorded /properties/reason: property removed" in capsys.readouterr().out
