"""A new filter writes its example call once, in its own test module.

The planted step stands for a new filter. The door tests read the example with the helpers tested
here.
"""

import json
import sys
import tomllib
import types
from typing import ClassVar, Literal, override

import pytest
from pydantic import BaseModel, Field, JsonValue
from tests.step_examples import EXAMPLE_NAME, StepExample, examples_of_new_kinds, filled, toml_table

from spectrafit.prep.base import PrepPreview
from spectrafit.project.hashing import ContentHash
from spectrafit.steps import Door, FetchDocument, Step, Unit, registered_steps

KIND = "planted_offset"
IDS = {"a": "sha256:" + "aa" * 32, "b": "sha256:" + "bb" * 32}
EXAMPLE = StepExample(
    step={
        "source": "@a",
        "others": ["@b", "@a"],
        "offset": 2.5,
        "wrap": True,
        "method": {"kind": 'a "quoted" name', "points": 3},
    }
)


class _Method(BaseModel):
    kind: str
    points: int


class _PlantedOffset(Step):
    unit: ClassVar[Unit] = "prepare"
    kind: ClassVar[str] = KIND
    summary: ClassVar[str] = "Add a constant to a stored signal."
    output_model: ClassVar[type[BaseModel]] = PrepPreview

    step: Literal["planted_offset"] = "planted_offset"
    source: ContentHash
    others: tuple[ContentHash, ...] = Field(min_length=1)
    offset: float
    wrap: bool
    method: _Method

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> PrepPreview:
        raise NotImplementedError


@pytest.fixture
def test_module(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    """Register the planted step and give it an empty test module.

    Args:
        monkeypatch (pytest.MonkeyPatch): Takes both away again.

    Returns:
        types.ModuleType: The module ``tests.test_prep_planted_offset``.
    """
    steps = {step.kind: step for step in registered_steps()}
    monkeypatch.setattr("spectrafit.steps._REGISTRY", {**steps, KIND: _PlantedOffset})
    module = types.ModuleType(f"tests.test_prep_{KIND}")
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return module


def _shipped() -> set[str]:
    return {cls.kind for cls in registered_steps() if cls.unit == "prepare"} - {KIND}


def test_no_kind_of_this_release_needs_an_example() -> None:
    assert examples_of_new_kinds(_shipped()) == {}


def test_a_new_kind_brings_the_example_of_its_own_test_module(
    test_module: types.ModuleType,
) -> None:
    setattr(test_module, EXAMPLE_NAME, EXAMPLE)
    assert examples_of_new_kinds(_shipped()) == {KIND: EXAMPLE}


def test_a_new_kind_without_an_example_is_told_where_to_write_it(
    test_module: types.ModuleType,
) -> None:
    assert not hasattr(test_module, EXAMPLE_NAME)
    with pytest.raises(TypeError, match=r"tests/test_prep_planted_offset\.py needs DOOR_EXAMPLE"):
        examples_of_new_kinds(_shipped())


def test_a_new_kind_without_a_test_module_is_refused(
    test_module: types.ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delitem(sys.modules, test_module.__name__)
    with pytest.raises(ModuleNotFoundError, match="test_prep_planted_offset"):
        examples_of_new_kinds(_shipped())


def test_the_json_and_the_toml_form_of_an_example_are_one_step() -> None:
    step: JsonValue = filled(dict(EXAMPLE.step), IDS)
    assert isinstance(step, dict)
    table = tomllib.loads(toml_table(StepExample(step=step)))
    assert table == step
    made = _PlantedOffset.model_validate_json(json.dumps(table))
    assert (made.source, made.others) == (IDS["a"], (IDS["b"], IDS["a"]))
    assert (made.offset, made.wrap, made.method.kind) == (2.5, True, 'a "quoted" name')
