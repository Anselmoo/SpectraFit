"""`import spectrafit as sf`: one typed function per registered step, run from the notebook door.

The generated functions are checked against the registry: keyword-only parameters equal to the
step's fields, the step's own default kept, and a body that runs exactly that step with its
output model. A step registered at run time is reached through the module ``__getattr__``.
"""

import ast
import inspect
import pydoc
import re
import types
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, ClassVar, Union, get_args, get_origin, get_type_hints, override

import pytest
from pydantic import BaseModel, ConfigDict
from pydantic_core import PydanticUndefined

import spectrafit as sf
from spectrafit import _facade
from spectrafit.errors import SpecError
from spectrafit.steps import _REGISTRY, Door, FetchDocument, Step, Unit, registered_steps


class _Seen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    label: str
    count: int
    door: Door


class _Plant(Step):
    unit: ClassVar[Unit] = "model"
    kind: ClassVar[str] = "planted_facade"
    summary: ClassVar[str] = "Echo the fields."
    output_model: ClassVar[type[BaseModel]] = _Seen

    label: str
    count: int = 2

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> _Seen:
        return _Seen(label=self.label, count=self.count, door=door)


LIFECYCLE = ["init_project", "open_project", "settings"]
"""The two facade functions that are no step."""


def test_the_package_exports_one_function_per_registered_step() -> None:
    kinds = [step_cls.kind for step_cls in registered_steps()]
    names = sorted([*kinds, *LIFECYCLE])
    assert sf.__all__ == ["__version__", *names]
    assert _facade.__all__ == names
    assert all(getattr(sf, name) is getattr(_facade, name) for name in names)
    assert set(kinds) <= set(dir(sf))
    assert dir(sf) == sorted(dir(sf))


def test_the_package_shows_no_name_that_only_its_own_file_needs() -> None:
    """Beside the functions stand only modules and functions of the package itself."""
    others = {name for name in dir(sf) if not name.startswith("_")} - set(sf.__all__)
    homes = {name: getattr(sf, name) for name in others}
    foreign = {
        name
        for name, held in homes.items()
        if not getattr(held, "__module__", getattr(held, "__name__", "")).startswith("spectrafit.")
    }
    assert foreign == set()
    imports = ("version", "logging", "importlib", "annotations", "TYPE_CHECKING")
    assert [name for name in imports if hasattr(sf, name)] == []


@pytest.mark.structural
@pytest.mark.parametrize("step_cls", registered_steps(), ids=lambda step_cls: step_cls.kind)
def test_the_function_takes_the_fields_and_keeps_the_defaults(step_cls: type[Step]) -> None:
    function = getattr(sf, step_cls.kind)
    parameters = inspect.signature(function).parameters
    switch = ["start_check"] if step_cls.repeats_starts else []
    assert list(parameters) == [*step_cls.model_fields, "project", *switch]
    assert [parameters[name].default for name in switch] == [True] * len(switch)
    assert parameters["project"].kind is inspect.Parameter.KEYWORD_ONLY
    assert parameters["project"].default is None
    for name, field in step_cls.model_fields.items():
        parameter = parameters[name]
        assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
        if field.is_required():
            assert parameter.default is inspect.Parameter.empty, name
        elif parameter.default is not _facade.UNSET:
            assert field.default is not PydanticUndefined, name
            assert parameter.default == field.default, name
    assert step_cls.summary.split()[0] in (function.__doc__ or "")


def _facade_names() -> dict[str, object]:
    """Import the names `_facade` reads under ``TYPE_CHECKING``, to resolve its annotations.

    Returns:
        dict[str, object]: The namespace of those imports.
    """
    tree = ast.parse(Path(_facade.__file__).read_text(encoding="utf-8"))
    [block] = [
        node
        for node in tree.body
        if isinstance(node, ast.If) and ast.unparse(node.test) == "TYPE_CHECKING"
    ]
    namespace: dict[str, object] = {}
    imports = ast.Module(body=block.body, type_ignores=[])
    exec(compile(imports, _facade.__file__, "exec"), namespace)  # noqa: S102  the module's own imports
    return namespace


def _plain(annotation: object) -> object:
    """Drop `Annotated` metadata and the facade's `Unset` marker from a type, at every depth.

    Args:
        annotation (object): A type.

    Returns:
        object: The type as two tuples that compare equal for equal types.
    """
    if get_origin(annotation) is Annotated:
        return _plain(get_args(annotation)[0])
    arguments = get_args(annotation)
    if not arguments:
        return annotation
    origin = get_origin(annotation)
    members = tuple(_plain(member) for member in arguments if member is not _facade.Unset)
    if origin in {Union, types.UnionType}:
        return members[0] if len(members) == 1 else frozenset(members)
    return (origin, members)


@pytest.mark.structural
@pytest.mark.parametrize("step_cls", registered_steps(), ids=lambda step_cls: step_cls.kind)
def test_the_function_has_the_types_of_the_step_and_returns_its_output(
    step_cls: type[Step],
) -> None:
    function = getattr(_facade, step_cls.kind)
    hints = get_type_hints(function, localns=_facade_names())
    assert hints["return"] is step_cls.output_model
    switch = {"start_check"} if step_cls.repeats_starts else set()
    assert set(hints) == {*step_cls.model_fields, "project", "return", *switch}
    for name, field in step_cls.model_fields.items():
        assert _plain(hints[name]) == _plain(field.annotation), name


class _Stop(Exception):  # noqa: N818  a test signal, not an error
    """Raised by the recording stand-in, so no output has to be built."""


_PROJECT = object()
"""A stand-in for the bound project: the facade passes it on unchanged."""


def _recorded(
    monkeypatch: pytest.MonkeyPatch, step_cls: type[Step], given: dict[str, object]
) -> tuple[type[Step], type[BaseModel], dict[str, object]]:
    """Call the facade function of a step with a recording stand-in for the runner.

    Args:
        monkeypatch (pytest.MonkeyPatch): Installs the stand-in.
        step_cls (type[Step]): The step.
        given (dict[str, object]): The keyword arguments.

    Returns:
        tuple[type[Step], type[BaseModel], dict[str, object]]: What the function passed on.
    """
    calls: list[tuple[type[Step], type[BaseModel], dict[str, object]]] = []

    def recording(
        called: type[Step], output: type[BaseModel], project: object, /, **fields: object
    ) -> BaseModel:
        assert project is _PROJECT
        calls.append((called, output, fields))
        raise _Stop

    monkeypatch.setattr(_facade, "_run", recording)
    with pytest.raises(_Stop):
        getattr(sf, step_cls.kind)(**given, project=_PROJECT)
    [call] = calls
    return call


@pytest.mark.parametrize("step_cls", registered_steps(), ids=lambda step_cls: step_cls.kind)
def test_the_function_passes_every_argument_to_exactly_its_step(
    step_cls: type[Step], monkeypatch: pytest.MonkeyPatch
) -> None:
    given = {name: object() for name in step_cls.model_fields}
    called, output, fields = _recorded(monkeypatch, step_cls, given)
    assert called is step_cls
    assert output is step_cls.output_model
    assert list(fields) == list(step_cls.model_fields)
    assert all(fields[name] is value for name, value in given.items())


@pytest.mark.parametrize("step_cls", registered_steps(), ids=lambda step_cls: step_cls.kind)
def test_a_left_out_argument_is_unset_or_the_field_default(
    step_cls: type[Step], monkeypatch: pytest.MonkeyPatch
) -> None:
    required = {
        name: object() for name, field in step_cls.model_fields.items() if field.is_required()
    }
    _, _, fields = _recorded(monkeypatch, step_cls, required)
    for name, field in step_cls.model_fields.items():
        if name in required:
            continue
        value = fields[name]
        assert value is _facade.UNSET or value == field.default, name


def test_a_step_registered_at_run_time_is_found_by_name(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(_REGISTRY, _Plant.kind, _Plant)
    assert sf.planted_facade(label="y") == _Seen(label="y", count=2, door="notebook")


@pytest.mark.structural
def test_a_run_time_function_carries_the_kind_and_summary(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(_REGISTRY, _Plant.kind, _Plant)
    function = sf.planted_facade
    assert isinstance(function, types.FunctionType)
    assert (function.__name__, function.__qualname__) == ("planted_facade", "planted_facade")
    assert function.__doc__ == _Plant.summary


def test_the_notebook_help_of_a_run_time_function_shows_the_step_summary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(_REGISTRY, _Plant.kind, _Plant)
    assert pydoc.plain(pydoc.render_doc(sf.planted_facade)).endswith(f"    {_Plant.summary}\n")


def test_a_left_out_parameter_keeps_the_step_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(_REGISTRY, _Plant.kind, _Plant)
    seen = sf.planted_facade(label="x", count=_facade.UNSET)
    assert seen == _Seen(label="x", count=2, door="notebook")


def test_the_fields_are_validated_by_the_step_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(_REGISTRY, _Plant.kind, _Plant)
    with pytest.raises(SpecError, match="count"):
        sf.planted_facade(label="x", count="many")


@pytest.mark.parametrize("name", ["no_such_step", "Not-A-Kind"], ids=str)
def test_an_unknown_name_is_an_attribute_error(name: str) -> None:
    with pytest.raises(AttributeError, match=f"has no attribute {name!r}"):
        getattr(sf, name)


@pytest.mark.parametrize("name", ["_private", "__wrapped__", "errors", "fitting", "cli"], ids=str)
def test_a_private_or_submodule_name_is_refused_without_reading_the_registry(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def tripwire() -> tuple[type[Step], ...]:
        pytest.fail("the registry was read")

    monkeypatch.setattr("spectrafit.steps.registered_steps", tripwire)
    monkeypatch.delattr(sf, name, raising=False)
    with pytest.raises(AttributeError, match=f"has no attribute {name!r}"):
        getattr(sf, name)


@pytest.mark.parametrize("given", [str, Path])
def test_a_project_folder_is_given_as_a_text_or_a_path(
    given: Callable[[Path], str | Path], tmp_path: Path
) -> None:
    root = sf.init_project(given(tmp_path)).root
    assert sf.open_project(given(tmp_path)).project.root == root


def test_the_package_docstring_names_the_first_steps_in_order() -> None:
    named = [word for word in re.findall(r"`(\w+)`", sf.__doc__ or "") if word in _facade.__all__]
    assert named == ["init_project", "open_project", "read", "fit", "commit", "write_report"]
