"""The tanh, generalised logistic and Tauc edges as SpectraFit 2 components.

Each kind maps 1:1 onto core's parameter names, is an edge by role, lists in
the kernel catalogue with its method id, has typed views of its references and fitted
cells, and derives the unit of every parameter from the signal's units: the rate of
the generalised logistic is per axis unit, and the scale of the Tauc power law is the value
unit over the axis unit raised to the fitted exponent.
"""

import pytest
from pydantic import ValidationError

from spectrafit.fitting._core import _MODEL_TYPES, to_graph
from spectrafit.model.catalogue import kernel_catalogue
from spectrafit.model.components import (
    FitModel,
    FittedParameter,
    GeneralisedLogistic,
    ParameterSpec,
    ParamRef,
    TanhStep,
    TaucEdge,
    UnknownParameterError,
    component_parameters,
    qualified,
)
from spectrafit.prep.units import parameter_units, unit_of

SPEC = ParameterSpec(value=1.0)
TANH = TanhStep(id="tanh", amplitude=SPEC, center=SPEC, sigma=SPEC)
RICHARDS = GeneralisedLogistic(id="rich", amplitude=SPEC, shift=SPEC, rate=SPEC, shape=SPEC)
TAUC = TaucEdge(id="gap", amplitude=SPEC, e_gap=SPEC, exponent=SPEC)
EDGES = (TANH, RICHARDS, TAUC)


def test_each_edge_kind_names_core_parameters_in_core_order() -> None:
    names = {c.kind: tuple(name for name, _ in component_parameters(c)) for c in EDGES}
    assert names == {
        "tanh_step": ("amplitude", "center", "sigma"),
        "generalised_logistic": ("amplitude", "shift", "rate", "shape"),
        "tauc": ("amplitude", "e_gap", "exponent"),
    }
    graph = to_graph(FitModel(components=EDGES))
    assert [node.model_type for node in graph.nodes] == [_MODEL_TYPES[c.kind] for c in EDGES]
    assert [str(node.model_type) for node in graph.nodes] == [c.kind for c in EDGES]


def test_the_catalogue_lists_each_edge_kind_as_an_edge_with_its_method_id() -> None:
    entries = {entry.kind: entry for entry in kernel_catalogue()}
    for component in EDGES:
        entry = entries[component.kind]
        assert entry.role == "edge"
        assert entry.amplitude == "amplitude"
        assert entry.method_id == f"lineshape-{component.kind.replace('_', '-')}"
        assert entry.parameters == tuple(name for name, _ in component_parameters(component))


def test_the_typed_references_name_each_parameter_of_its_component() -> None:
    assert TANH.ref.sigma == ParamRef(kind="tanh_step", id="tanh", param="sigma")
    assert RICHARDS.ref.rate == ParamRef(kind="generalised_logistic", id="rich", param="rate")
    assert RICHARDS.ref.shape.param == "shape"
    assert RICHARDS.ref.shift.param == "shift"
    assert RICHARDS.ref.amplitude.param == "amplitude"
    assert TAUC.ref.e_gap == ParamRef(kind="tauc", id="gap", param="e_gap")
    assert TAUC.ref.exponent.param == "exponent"
    assert TAUC.ref.amplitude.param == "amplitude"


@pytest.mark.parametrize("component", EDGES, ids=lambda c: c.kind)
def test_the_fitted_view_returns_each_cell_and_names_a_missing_one(
    component: TanhStep | GeneralisedLogistic | TaucEdge,
) -> None:
    cells = {
        name: FittedParameter(name=qualified(component, name), value=float(position))
        for position, (name, _) in enumerate(component_parameters(component))
    }
    view = component.values(cells)
    assert [getattr(view, name).value for name in cells] == [float(i) for i in range(len(cells))]
    last = next(reversed(cells))
    with pytest.raises(UnknownParameterError, match=last):
        component.values({name: cell for name, cell in cells.items() if name != last})


def test_edge_parameters_take_their_units_from_the_signal() -> None:
    units = parameter_units(FitModel(components=EDGES), axis_unit="eV", value_unit="counts")
    expected = {
        TANH: ("counts", "eV", "eV"),
        RICHARDS: ("counts", "1", "1/eV", "1"),
        TAUC: ("counts/eV^exponent", "eV", "1"),
    }
    assert units == {
        qualified(component, name): unit
        for component, spelled in expected.items()
        for (name, _), unit in zip(component_parameters(component), spelled, strict=True)
    }


@pytest.mark.parametrize(
    ("axis", "value", "per_axis", "power_scale"),
    [
        ("eV", "a.u.", "1/eV", "a.u./eV^exponent"),
        ("cm^-1", "counts/s", "1/(cm^-1)", "(counts/s)/(cm^-1)^exponent"),
        ("1", "counts", "1", "counts"),
        ("s", "1", "1/s", "1/s^exponent"),
    ],
)
def test_a_rate_and_a_power_law_scale_spell_their_units_one_way(
    axis: str, value: str, per_axis: str, power_scale: str
) -> None:
    assert unit_of("per_axis", axis_unit=axis, value_unit=value) == per_axis
    assert unit_of("value_per_axis_to_exponent", axis_unit=axis, value_unit=value) == power_scale


def test_a_component_refuses_a_parameter_of_another_kind() -> None:
    with pytest.raises(ValidationError, match="center"):
        TaucEdge.model_validate(
            {"id": "gap", "amplitude": SPEC, "e_gap": SPEC, "exponent": SPEC, "center": SPEC}
        )
