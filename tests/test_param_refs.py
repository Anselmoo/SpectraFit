"""Typed parameter references and typed result views.

`values_of` and `get` raise on an unknown id or a kind mismatch; `ParamRef` is frozen, compares
by value and has no operators; a view has the parameter names of its component and is never a
base class of one, and `HasValues` is an allowed protocol; `qualified` builds
``"<id>.<parameter>"``. `parse_qualified` is the validator of the strings that cross a boundary:
MCP and JSON are tested here, the core FFI in ``tests/test_core_adapter.py``. No shipped TOML
input takes a qualified name yet, so TOML is tested with a planted document only.
"""

import json
import tomllib
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import ClassVar, Final, cast, get_args, is_protocol, override

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError
from hypothesis import given
from hypothesis import strategies as st
from pydantic import BaseModel, TypeAdapter, ValidationError, field_validator
from tests.model_results import (
    fitted_cells,
    four_kind_model,
    four_kinds,
    result_for,
    result_with,
    six_kind_model,
    six_kinds,
)
from tests.report_fit import gaussian_request
from tests.test_class_shape import ALLOWED_PROTOCOLS

from spectrafit.cli import app, build_cli, run_cli
from spectrafit.cli._exit_codes import DATA, OK
from spectrafit.errors import SpectraFitError
from spectrafit.fitting import FittedParameter, HasValues, values_of
from spectrafit.fitting.seed import SeedError, SetStart, apply_patches
from spectrafit.fitting.values import InconsistentResultError
from spectrafit.mcp import build_server
from spectrafit.model.components import (
    ArctanStep,
    ComponentKindError,
    ComponentModel,
    GaussianPeak,
    LinearBackground,
    LorentzianPeak,
    ParameterSpec,
    ParamRef,
    PeakParams,
    QuadraticBackground,
    QuadraticParams,
    QualifiedNameError,
    UnknownComponentError,
    UnknownParameterError,
    component_by_id,
    component_parameters,
    get,
    parameter_names,
    parse_qualified,
    qualified,
)
from spectrafit.schema import Document, load_input
from spectrafit.schema.version import SchemaVer
from spectrafit.steps import Door, FetchDocument, Step

PRE1, LOR, BG, C0 = four_kinds()
MODEL = four_kind_model()
STEP, QUAD = six_kinds()[4:]
SIX = six_kind_model()
COMPONENT = TypeAdapter(ComponentModel)
IDENT = st.from_regex(r"[A-Za-z_][A-Za-z0-9_]{0,8}", fullmatch=True)


def test_a_ref_compares_and_hashes_by_value() -> None:
    again = ParamRef(kind="gaussian", id="pre1", param="center")
    assert PRE1.ref.center == again
    assert hash(PRE1.ref.center) == hash(again)
    assert len({PRE1.ref.center, again}) == 1
    assert PRE1.ref.center != PRE1.ref.sigma
    assert PRE1.ref.center != ParamRef(kind="lorentzian", id="pre1", param="center")


@given(kind=IDENT, ident=IDENT, param=IDENT, other=IDENT)
def test_ref_equality_is_field_equality(kind: str, ident: str, param: str, other: str) -> None:
    ref = ParamRef(kind=kind, id=ident, param=param)
    assert ref == ParamRef(kind=kind, id=ident, param=param)
    assert (ref == ParamRef(kind=kind, id=ident, param=other)) == (param == other)


def test_a_ref_is_frozen() -> None:
    ref = PRE1.ref.center
    with pytest.raises(ValidationError):
        ref.param = "sigma"  # ty: ignore[invalid-assignment]  # frozen: the assignment must fail


def test_a_ref_forbids_extra_fields() -> None:
    with pytest.raises(ValidationError):
        ParamRef.model_validate({"kind": "gaussian", "id": "a", "param": "center", "x": 1})


ARITHMETIC: Final = ("add", "sub", "mul", "truediv", "floordiv", "mod", "pow", "matmul")
OPERATORS: Final = (
    *(f"__{prefix}{name}__" for name in ARITHMETIC for prefix in ("", "r", "i")),
    "__neg__",
    "__pos__",
    "__abs__",
    "__invert__",
    "__lt__",
    "__le__",
    "__gt__",
    "__ge__",
)
"""Every arithmetic and ordering dunder a `ParamRef` must not have, with the reflected and in-place
forms of the binary ones."""


def defined_operators(cls: type) -> tuple[str, ...]:
    """List the operator dunders a class defines beyond `pydantic.BaseModel`.

    Args:
        cls (type): A subclass of `BaseModel`.

    Returns:
        tuple[str, ...]: The names in `OPERATORS` found in the namespace of a class that sits
            before `BaseModel` in the MRO of ``cls``, in `OPERATORS` order.
    """
    own = cls.__mro__[: cls.__mro__.index(BaseModel)]
    return tuple(name for name in OPERATORS if any(name in vars(base) for base in own))


def test_a_ref_defines_no_arithmetic_or_ordering_operator() -> None:
    assert defined_operators(ParamRef) == ()


def test_the_operator_list_has_thirty_two_distinct_names() -> None:
    assert len(set(OPERATORS)) == len(OPERATORS) == 32  # 8 * 3 + 4 + 4


def planted_operator(*_: object) -> object:
    """Stand in for any operator method of a planted violation.

    Args:
        *_ (object): The operands, ignored.

    Returns:
        object: ``NotImplemented``.
    """
    return NotImplemented


@pytest.mark.parametrize("name", OPERATORS)
def test_the_structural_check_flags_a_ref_that_defines_an_operator(name: str) -> None:
    planted = type("Planted", (ParamRef,), {name: planted_operator})
    assert defined_operators(planted) == (name,)


def test_ref_gives_kind_id_and_parameter_of_every_component() -> None:
    def refs(view: BaseModel) -> tuple[ParamRef, ...]:
        cells = (getattr(view, name) for name in type(view).model_fields)
        return tuple(cell for cell in cells if isinstance(cell, ParamRef))

    assert refs(PRE1.ref) == tuple(
        ParamRef(kind="gaussian", id="pre1", param=p) for p in ("amplitude", "center", "sigma")
    )
    assert refs(LOR.ref) == tuple(
        ParamRef(kind="lorentzian", id="lor", param=p) for p in ("amplitude", "center", "sigma")
    )
    assert refs(BG.ref) == tuple(
        ParamRef(kind="linear", id="bg", param=p) for p in ("slope", "intercept")
    )
    assert refs(C0.ref) == (ParamRef(kind="constant", id="c0", param="c"),)


def test_values_of_gives_the_fitted_cells_by_parameter() -> None:
    result = result_for(MODEL)
    view = values_of(result, PRE1)
    assert isinstance(view.center, FittedParameter)
    assert (view.center.name, view.center.value) == ("pre1.center", 1.5)
    assert values_of(result, LOR).sigma.name == "lor.sigma"
    assert values_of(result, BG).intercept.name == "bg.intercept"
    assert values_of(result, C0).c.name == "c0.c"


def test_values_of_finds_a_warm_start_copy_by_kind_and_id() -> None:
    result = result_for(MODEL)
    warm = four_kinds(start=7.0)[0]
    assert warm != PRE1
    assert values_of(result, warm).center.value == 1.5


def test_values_of_an_unknown_id_raises() -> None:
    spec = ParameterSpec(value=1.0)
    stranger = GaussianPeak(id="zzz", amplitude=spec, center=spec, sigma=spec)
    with pytest.raises(UnknownComponentError) as caught:
        values_of(result_for(MODEL), stranger)
    assert isinstance(caught.value, SpectraFitError)
    assert isinstance(caught.value, LookupError)
    assert "zzz" in str(caught.value)


def test_values_of_a_kind_mismatch_raises_a_type_error() -> None:
    spec = ParameterSpec(value=1.0)
    impostor = LorentzianPeak(id="pre1", amplitude=spec, center=spec, sigma=spec)
    with pytest.raises(ComponentKindError) as caught:
        values_of(result_for(MODEL), impostor)
    assert isinstance(caught.value, SpectraFitError)
    assert isinstance(caught.value, TypeError)
    assert "pre1" in str(caught.value)


def _refused(cells: tuple[FittedParameter, ...], component: ComponentModel) -> str:
    with pytest.raises(InconsistentResultError) as caught:
        values_of(result_with(MODEL, cells), component)
    assert isinstance(caught.value, SpectraFitError)
    assert isinstance(caught.value, ValueError)
    assert not isinstance(caught.value, LookupError)
    assert "Next step" in str(caught.value)
    return str(caught.value)


def test_values_of_names_a_parameter_the_outcome_lacks() -> None:
    lacking = qualified(PRE1, "center")
    cells = tuple(cell for cell in fitted_cells(MODEL) if cell.name != lacking)
    message = _refused(cells, PRE1)
    assert lacking in message
    assert "no fitted cell" in message


def test_values_of_refuses_a_cell_missing_for_another_component() -> None:
    lacking = qualified(BG, "slope")
    cells = tuple(cell for cell in fitted_cells(MODEL) if cell.name != lacking)
    message = _refused(cells, PRE1)
    assert lacking in message
    assert "no fitted cell" in message


def test_values_of_refuses_a_name_that_is_not_a_parameter_of_the_model() -> None:
    extra = FittedParameter(name="ghost.center", value=1.0)
    message = _refused((*fitted_cells(MODEL), extra), PRE1)
    assert "ghost.center" in message
    assert "not a parameter of its model" in message


def test_values_of_refuses_a_name_the_outcome_lists_twice() -> None:
    cells = fitted_cells(MODEL)
    twice = cells[1]
    assert twice.name == qualified(PRE1, "center")
    message = _refused((*cells, twice), PRE1)
    assert twice.name in message
    assert "more than once" in message


def test_values_of_refuses_a_duplicate_of_another_component() -> None:
    cells = fitted_cells(MODEL)
    message = _refused((*cells, cells[0]), BG)
    assert cells[0].name in message
    assert "more than once" in message


def test_values_of_a_consistent_result_ignores_the_order_of_the_cells() -> None:
    cells = tuple(reversed(fitted_cells(MODEL)))
    assert values_of(result_with(MODEL, cells), PRE1).center.name == "pre1.center"


def test_a_view_refuses_a_cell_that_is_not_a_fitted_parameter() -> None:
    wrong = {"amplitude": 1.0, "center": "x", "sigma": None}
    with pytest.raises(ValidationError):
        PRE1.values(cast("Mapping[str, FittedParameter]", wrong))


@pytest.mark.parametrize("component", [PRE1, LOR, BG, C0, STEP, QUAD], ids=lambda c: c.id)
def test_the_runtime_schema_of_a_view_names_its_cell_type(component: ComponentModel) -> None:
    values = type(component.values(cells_of(component))).model_json_schema()
    refs = type(component.ref).model_json_schema()
    assert set(values["$defs"]) == {"FittedParameter"}
    assert set(refs["$defs"]) == {"ParamRef"}
    assert {cell["$ref"] for cell in values["properties"].values()} == {"#/$defs/FittedParameter"}
    assert {cell["$ref"] for cell in refs["properties"].values()} == {"#/$defs/ParamRef"}


def test_values_raises_a_clear_error_for_a_missing_cell() -> None:
    cell = FittedParameter(name="pre1.center", value=1.0)
    with pytest.raises(UnknownParameterError) as caught:
        PRE1.values({"center": cell})
    assert "amplitude" in str(caught.value)
    assert "Next step" in str(caught.value)


def test_get_returns_the_component_of_the_asked_class() -> None:
    assert get(MODEL, "bg", LinearBackground) == BG
    assert component_by_id(MODEL, "pre1") == PRE1


def test_get_raises_a_type_error_on_a_kind_mismatch() -> None:
    with pytest.raises(TypeError) as caught:
        get(MODEL, "bg", GaussianPeak)
    assert isinstance(caught.value, ComponentKindError)


@pytest.mark.parametrize(
    "lookup", [lambda: get(MODEL, "nope", GaussianPeak), lambda: component_by_id(MODEL, "nope")]
)
def test_an_unknown_id_raises_a_lookup_error(lookup: Callable[[], object]) -> None:
    with pytest.raises(LookupError) as caught:
        lookup()
    assert isinstance(caught.value, UnknownComponentError)


def test_a_huge_unknown_id_is_not_echoed_in_full() -> None:
    with pytest.raises(UnknownComponentError) as caught:
        component_by_id(MODEL, "x" * 10_000)
    assert len(str(caught.value)) < 500


def test_qualified_joins_the_id_and_the_parameter() -> None:
    assert qualified(PRE1, "center") == "pre1.center"
    assert qualified(C0, "c") == "c0.c"


def test_qualified_names_agree_with_parameter_names() -> None:
    built = tuple(
        qualified(component, name)
        for component in MODEL.components
        for name, _ in component_parameters(component)
    )
    assert built == parameter_names(MODEL)


@pytest.mark.parametrize("name", ["slope", "kind", "id", "", "center.x", "ROLE"])
def test_qualified_refuses_a_name_that_is_not_a_parameter(name: str) -> None:
    with pytest.raises(UnknownParameterError):
        qualified(PRE1, name)


def test_parse_qualified_gives_the_ref_of_the_component() -> None:
    assert parse_qualified(MODEL, "pre1.center") == PRE1.ref.center
    assert parse_qualified(MODEL, qualified(BG, "slope")) == BG.ref.slope
    assert parse_qualified(MODEL, "c0.c") == C0.ref.c


def test_parse_qualified_round_trips_every_parameter_name() -> None:
    for name in parameter_names(MODEL):
        ref = parse_qualified(MODEL, name)
        assert qualified(component_by_id(MODEL, ref.id), ref.param) == name


def test_parse_qualified_refuses_an_unknown_component() -> None:
    with pytest.raises(UnknownComponentError):
        parse_qualified(MODEL, "nope.center")


def test_parse_qualified_refuses_an_unknown_parameter() -> None:
    with pytest.raises(UnknownParameterError):
        parse_qualified(MODEL, "pre1.slope")


@pytest.mark.parametrize("text", ["pre1", "", "pre1.center.x", ".center", "pre1.", "."])
def test_parse_qualified_refuses_a_malformed_string(text: str) -> None:
    with pytest.raises(QualifiedNameError) as caught:
        parse_qualified(MODEL, text)
    assert isinstance(caught.value, SpectraFitError)
    assert isinstance(caught.value, ValueError)
    assert "Next step" in str(caught.value)


def test_parse_qualified_does_not_echo_a_huge_string() -> None:
    with pytest.raises(QualifiedNameError) as caught:
        parse_qualified(MODEL, "a." * 10_000)
    assert len(str(caught.value)) < 500


def parameter_field_names(component: ComponentModel) -> tuple[str, ...]:
    """Give the names of the ParameterSpec fields of a component, in order.

    Args:
        component (ComponentModel): The component.

    Returns:
        tuple[str, ...]: Names from `component_parameters`.
    """
    return tuple(name for name, _ in component_parameters(component))


def view_mismatch(names: tuple[str, ...], view: type[BaseModel]) -> str | None:
    """Compare the fields of a view class with a component's parameter names.

    Args:
        names (tuple[str, ...]): The ParameterSpec field names, in order.
        view (type[BaseModel]): A view class, generic origin or parametrised.

    Returns:
        str | None: A description of the difference, None if the fields equal ``names``.
    """
    fields = tuple(view.model_fields)
    if fields == names:
        return None
    return f"{view.__name__} has {fields}, the component has {names}"


def view_bases(component_class: type, views: tuple[type, ...]) -> tuple[type, ...]:
    """List the classes in a component's MRO that are one of the views or a subclass of one.

    Args:
        component_class (type): A component class.
        views (tuple[type, ...]): View classes, generic origins and parametrisations.

    Returns:
        tuple[type, ...]: Empty when no view is a base class of the component.
    """
    return tuple(
        base for base in component_class.__mro__ if any(issubclass(base, view) for view in views)
    )


def sample(component_class: type[BaseModel]) -> ComponentModel:
    """Build a component of a class with every parameter at 1.

    Args:
        component_class (type[BaseModel]): A class of the `ComponentModel` union.

    Returns:
        ComponentModel: An instance with id ``c``.
    """
    fields = component_class.model_fields
    data = {
        name: {"value": 1.0} for name, field in fields.items() if field.annotation is ParameterSpec
    }
    return COMPONENT.validate_python({"kind": fields["kind"].default, "id": "c", **data})


CLASSES = get_args(ComponentModel.__value__)


def cells_of(component: ComponentModel) -> dict[str, FittedParameter]:
    """Build one fitted cell for every parameter of a component.

    Args:
        component (ComponentModel): The component.

    Returns:
        dict[str, FittedParameter]: Cells by unqualified parameter name, every value 1.
    """
    return {
        name: FittedParameter(name=qualified(component, name), value=1.0)
        for name in parameter_field_names(component)
    }


def view_classes(component: ComponentModel) -> tuple[type[BaseModel], ...]:
    """Give the view classes of a component: the parametrised ones and their generic origin.

    The classes come from what ``component.ref`` and ``component.values`` return, so a new
    component class is covered without a list to extend.

    Args:
        component (ComponentModel): The component.

    Returns:
        tuple[type[BaseModel], ...]: The reference view, the value view and the generic class
            of each, in that order.
    """
    parametrised = (type(component.ref), type(component.values(cells_of(component))))
    origins = tuple(
        origin
        for cls in parametrised
        if (origin := cls.__pydantic_generic_metadata__["origin"]) is not None
    )
    return (*parametrised, *origins)


ALL_VIEWS = tuple(
    cls for component_class in CLASSES for cls in view_classes(sample(component_class))
)


@pytest.mark.parametrize("component_class", CLASSES, ids=lambda cls: cls.__name__)
def test_every_view_is_parametrised_from_a_generic_origin(component_class: type[BaseModel]) -> None:
    component = sample(component_class)
    origins = [
        type(view).__pydantic_generic_metadata__["origin"]
        for view in (component.ref, component.values(cells_of(component)))
    ]
    assert None not in origins
    assert len(view_classes(component)) == 4  # two parametrised, two origins


@pytest.mark.parametrize("component_class", CLASSES, ids=lambda cls: cls.__name__)
def test_every_view_has_the_fields_of_its_component_and_is_no_base_of_it(
    component_class: type[BaseModel],
) -> None:
    component = sample(component_class)
    names = parameter_field_names(component)
    assert names
    assert [view_mismatch(names, view) for view in view_classes(component)] == [None] * 4
    assert view_bases(component_class, ALL_VIEWS) == ()


def test_the_gate_flags_a_view_with_other_fields() -> None:
    names = parameter_field_names(BG)
    assert view_mismatch(names, type(BG.ref)) is None
    assert view_mismatch(names, type(PRE1.ref)) is not None
    assert view_mismatch(("center", "sigma", "amplitude"), type(PRE1.ref)) is not None


def test_the_gate_flags_a_component_that_inherits_a_view() -> None:
    class Plain(BaseModel):
        pass

    class Bad(PeakParams[int]):
        pass

    class AlsoBad(Plain, PeakParams[int]):
        pass

    views = (PeakParams, PeakParams[int])
    assert view_bases(Plain, views) == ()
    assert PeakParams[int] in view_bases(Bad, views)
    assert Bad in view_bases(Bad, views)
    assert PeakParams in view_bases(AlsoBad, views)


def test_has_values_is_a_protocol_listed_in_allowed_protocols() -> None:
    assert is_protocol(HasValues)
    assert f"{HasValues.__module__}.{HasValues.__qualname__}" in ALLOWED_PROTOCOLS


SPEC = ParameterSpec(value=1.0)
IMPOSTOR = LorentzianPeak(id="pre1", amplitude=SPEC, center=SPEC, sigma=SPEC)
CELL = "pass one cell for every parameter of the component"
RESULT = (
    "pass a result of fit_spectrum, or rebuild it so that its outcome lists every parameter "
    "of its model exactly once"
)
KIND = "pass the component of the same kind and id as in the fitted model"


@pytest.mark.parametrize(
    ("trigger", "problem", "next_step"),
    [
        (lambda: PRE1.values({}), "component 'pre1' has no fitted cell for 'amplitude'", CELL),
        (lambda: LOR.values({}), "component 'lor' has no fitted cell for 'amplitude'", CELL),
        (lambda: BG.values({}), "component 'bg' has no fitted cell for 'slope'", CELL),
        (lambda: C0.values({}), "component 'c0' has no fitted cell for 'c'", CELL),
        (
            lambda: qualified(PRE1, "slope"),
            "component 'pre1' has no parameter 'slope'",
            "use one of amplitude, center, sigma",
        ),
        (
            lambda: component_by_id(MODEL, "nope"),
            "the model has no component 'nope'",
            "use one of pre1, lor, bg, c0",
        ),
        (
            lambda: get(MODEL, "bg", GaussianPeak),
            "component 'bg' is a linear component, not a GaussianPeak",
            "ask for LinearBackground",
        ),
        (
            lambda: parse_qualified(MODEL, "pre1"),
            "'pre1' is not <component id>.<parameter>",
            "write one component id, one dot and one parameter name",
        ),
        (
            lambda: values_of(result_with(MODEL, fitted_cells(MODEL)[1:]), PRE1),
            "the result has no fitted cell for 'pre1.amplitude'",
            RESULT,
        ),
        (
            lambda: values_of(
                result_with(MODEL, (*fitted_cells(MODEL), fitted_cells(MODEL)[1])), PRE1
            ),
            "the result lists 'pre1.center' more than once",
            RESULT,
        ),
        (
            lambda: values_of(
                result_with(
                    MODEL, (*fitted_cells(MODEL), FittedParameter(name="ghost.x", value=1.0))
                ),
                PRE1,
            ),
            "the result lists 'ghost.x', which is not a parameter of its model",
            RESULT,
        ),
        (
            lambda: values_of(result_for(MODEL), IMPOSTOR),
            "component 'pre1' is a gaussian component in the result, not a 'lorentzian' component",
            KIND,
        ),
    ],
    ids=[
        "missing-gaussian",
        "missing-lorentzian",
        "missing-linear",
        "missing-constant",
        "unknown-parameter",
        "unknown-component",
        "kind-mismatch-get",
        "malformed",
        "missing-in-result",
        "duplicate-in-result",
        "extra-in-result",
        "kind-mismatch-values-of",
    ],
)
def test_the_error_messages_name_the_problem_and_the_next_step(
    trigger: Callable[[], object], problem: str, next_step: str
) -> None:
    with pytest.raises(SpectraFitError) as caught:
        trigger()
    assert str(caught.value) == f"{problem}. Next step: {next_step}."


def test_values_of_gives_the_cells_of_the_edge_and_the_parabola() -> None:
    result = result_for(SIX)
    assert values_of(result, STEP).center.value == 1.5
    assert values_of(result, STEP).sigma.name == qualified(STEP, "sigma")
    assert values_of(result, QUAD).offset.name == qualified(QUAD, "offset")
    assert values_of(result, QUAD).amplitude.value == 1.5


def test_values_of_an_edge_with_the_kind_of_a_peak_raises_a_type_error() -> None:
    spec = ParameterSpec(value=1.0)
    impostor = GaussianPeak(id=STEP.id, amplitude=spec, center=spec, sigma=spec)
    with pytest.raises(ComponentKindError):
        values_of(result_for(SIX), impostor)
    with pytest.raises(ComponentKindError):
        get(SIX, STEP.id, GaussianPeak)
    with pytest.raises(ComponentKindError):
        get(SIX, QUAD.id, LinearBackground)


def test_values_of_an_edge_or_a_parabola_that_is_absent_from_the_result_raises() -> None:
    """An id that is not in ``result.request.model`` is refused for the two new kinds."""
    spec = ParameterSpec(value=1.0)
    step = ArctanStep(id="zzz", amplitude=spec, center=spec, sigma=spec)
    bowl = QuadraticBackground(id="yyy", amplitude=spec, center=spec, offset=spec)
    result = result_for(SIX)
    for stranger in (step, bowl):
        with pytest.raises(UnknownComponentError) as caught:
            values_of(result, stranger)
        assert stranger.id in str(caught.value)
    with pytest.raises(UnknownComponentError):
        get(SIX, "zzz", ArctanStep)
    with pytest.raises(UnknownComponentError):
        get(SIX, "yyy", QuadraticBackground)


def test_the_edge_shares_the_peak_view_and_the_parabola_has_its_own() -> None:
    assert type(STEP.ref) is type(PRE1.ref) is PeakParams[ParamRef]
    assert type(QUAD.ref) is QuadraticParams[ParamRef]
    assert tuple(QuadraticParams.model_fields) == ("amplitude", "center", "offset")
    assert {c.id: c.ROLE for c in SIX.components} == {
        "pre1": "peak",
        "lor": "peak",
        "bg": "background",
        "c0": "background",
        "edge": "edge",
        "q": "background",
    }


def test_qualified_joins_the_id_and_the_parameter_of_the_edge_and_the_parabola() -> None:
    assert qualified(STEP, "sigma").split(".") == [STEP.id, "sigma"]
    assert qualified(QUAD, "offset").split(".") == [QUAD.id, "offset"]
    built = tuple(
        qualified(component, name)
        for component in SIX.components
        for name, _ in component_parameters(component)
    )
    assert built == parameter_names(SIX)
    assert parse_qualified(SIX, qualified(QUAD, "center")) == QUAD.ref.center


def test_the_parabola_has_no_sigma_and_the_edge_has_no_offset() -> None:
    with pytest.raises(UnknownParameterError):
        qualified(QUAD, "sigma")
    with pytest.raises(UnknownParameterError):
        qualified(STEP, "offset")


def test_ref_gives_kind_id_and_parameter_of_the_edge_and_the_parabola() -> None:
    assert STEP.ref == PeakParams[ParamRef](
        amplitude=ParamRef(kind="arctan_step", id="edge", param="amplitude"),
        center=ParamRef(kind="arctan_step", id="edge", param="center"),
        sigma=ParamRef(kind="arctan_step", id="edge", param="sigma"),
    )
    assert QUAD.ref == QuadraticParams[ParamRef](
        amplitude=ParamRef(kind="quadratic", id="q", param="amplitude"),
        center=ParamRef(kind="quadratic", id="q", param="center"),
        offset=ParamRef(kind="quadratic", id="q", param="offset"),
    )


@pytest.mark.parametrize("component", [STEP, QUAD], ids=lambda c: c.id)
def test_values_gives_each_cell_of_the_edge_and_the_parabola_by_name(
    component: ComponentModel,
) -> None:
    cells = {
        name: FittedParameter(name=qualified(component, name), value=float(index))
        for index, name in enumerate(parameter_field_names(component))
    }
    view = component.values(cells)
    assert {name: getattr(view, name) for name in cells} == cells


@pytest.mark.parametrize(
    ("component", "missing"), [(STEP, "amplitude"), (QUAD, "amplitude")], ids=["edge", "parabola"]
)
def test_values_of_the_edge_and_the_parabola_name_the_component_of_a_missing_cell(
    component: ComponentModel, missing: str
) -> None:
    with pytest.raises(UnknownParameterError) as caught:
        component.values({})
    assert str(caught.value) == (
        f"component {component.id!r} has no fitted cell for {missing!r}. Next step: {CELL}."
    )


def test_values_of_the_parabola_name_each_parameter_it_lacks() -> None:
    cells = cells_of(QUAD)
    for missing in ("amplitude", "center", "offset"):
        partial = {name: cell for name, cell in cells.items() if name != missing}
        with pytest.raises(UnknownParameterError, match=missing):
            QUAD.values(partial)


@pytest.mark.parametrize(
    ("component", "parameter"),
    [("ghost", "center"), ("pre1", "slope")],
    ids=["component", "parameter"],
)
def test_a_set_start_patch_naming_an_unknown_parameter_is_refused(
    component: str, parameter: str
) -> None:
    """The MCP door's `fit_apply_patch` takes id and parameter apart; both are checked."""
    patch = SetStart(component=component, parameter=parameter, spec=ParameterSpec(value=1.0))
    with pytest.raises(SeedError):
        apply_patches(MODEL, (patch,))


_P: Final = ParameterSpec(value=1.0)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


class _Named(BaseModel):
    ok: bool


class _NamesAParameter(Step):
    """A step whose input is a boundary string, checked against the model on the way in."""

    unit = "model"
    kind = "names_a_parameter"
    summary = "Take a qualified parameter name."
    output_model: ClassVar[type[BaseModel]] = _Named

    name: str

    @field_validator("name")
    @classmethod
    def _known(cls, name: str) -> str:
        parse_qualified(MODEL, name)
        return name

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> _Named:
        return _Named(ok=True)


_REFUSED_NAMES: Final = (
    (
        qualified(GaussianPeak(id="ghost", amplitude=_P, center=_P, sigma=_P), "center"),
        UnknownComponentError,
    ),
    (f"{PRE1.id}.ghost", UnknownParameterError),
    ("ghost", QualifiedNameError),
)


class _NamesInADocument(Document):
    """A user document that holds a boundary string, checked against the model on the way in."""

    DOC_TYPE: ClassVar[str] = "names_in_a_document"
    SCHEMA_VERSION: ClassVar[SchemaVer] = SchemaVer.parse("1-0-0")

    name: str

    @field_validator("name")
    @classmethod
    def _known(cls, name: str) -> str:
        parse_qualified(MODEL, name)
        return name


@pytest.mark.anyio
@pytest.mark.parametrize(("name", "error"), _REFUSED_NAMES)
async def test_every_door_passes_a_validator_s_name_error_on_unchanged(
    name: str, error: type[SpectraFitError], capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(error) as refused:
        parse_qualified(MODEL, name)
    text = str(refused.value)
    code = run_cli(build_cli((_NamesAParameter,)), ["model", "names-a-parameter", "--name", name])
    captured = capsys.readouterr()
    assert (code, captured.out, captured.err) == (DATA, "", f"{text}\n")
    async with Client(build_server(steps=(_NamesAParameter,))) as client:
        with pytest.raises(ToolError) as raised:
            await client.call_tool("model_names_a_parameter", {"step": {"name": name}})
    assert str(raised.value) == text
    for data in (tomllib.loads(f'name = "{name}"'), json.loads(json.dumps({"name": name}))):
        with pytest.raises(error) as read:
            load_input(_NamesInADocument, data)
        assert str(read.value) == text


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("parts", "error"),
    [
        (("ghost", "center"), UnknownComponentError),
        ((None, "ghost"), UnknownParameterError),
        (("ghost",), QualifiedNameError),
    ],
    ids=["component", "parameter", "malformed"],
)
async def test_an_unknown_qualified_name_is_refused_at_the_mcp_and_json_boundaries(
    parts: tuple[str | None, ...],
    error: type[SpectraFitError],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`build_report` is the shipped step with qualified names in its input, in ``units``.

    The JSON boundary is the CLI option, which reads the names as user JSON; MCP reads them as
    tool input. Both give the typed error's own text and no report, and both take the name of a
    parameter the model has. The case is the one of ``tests/test_report_doors.py``. The core FFI
    is tested in ``tests/test_core_adapter.py``. No TOML input takes such a name yet, so
    this test has no TOML case.
    """
    request = gaussian_request()
    known = qualified(request.model.components[0], "center")
    name = ".".join(part or request.model.components[0].id for part in parts)
    with pytest.raises(error) as refused:
        parse_qualified(request.model, name)
    text = str(refused.value)
    request_file = tmp_path / "request.json"
    request_file.write_text(request.model_dump_json(), encoding="utf-8")
    command = ["report", "build-report", "--request", f"@{request_file}", "--title", "t", "--json"]

    def through_json(unit_of: str) -> tuple[int, str, str]:
        code = run_cli(app, [*command, "--units", json.dumps([{"name": unit_of, "unit": "eV"}])])
        captured = capsys.readouterr()
        return code, captured.out, captured.err

    assert through_json(name) == (DATA, "", f"{text}\n")
    code, out, _ = through_json(known)
    assert code == OK
    assert out
    step = {"request": json.loads(request.model_dump_json()), "title": "t"}
    async with Client(build_server()) as client:
        with pytest.raises(ToolError) as raised:
            await client.call_tool(
                "report_build_report", {"step": {**step, "units": [{"name": name, "unit": "eV"}]}}
            )
        taken = await client.call_tool(
            "report_build_report", {"step": {**step, "units": [{"name": known, "unit": "eV"}]}}
        )
    assert str(raised.value) == text
    assert taken.structured_content is not None
