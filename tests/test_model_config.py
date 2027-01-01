"""One ConfigDict rule for every model, as a ratchet.

Rule: every model defined in spectrafit is frozen and extra="forbid" (stored documents
too: unknown stored keys are held by the reader in `extensions`, never by
extra="allow"). Stored envelopes are strict. Exceptions are listed with a reason and the
tables may only shrink: an entry that no longer needs its exception fails.
"""

import importlib
import inspect
import pkgutil
from typing import TypeAliasType, get_args

import pytest
from pydantic import BaseModel

import spectrafit
from spectrafit.fitting.types import FitResult

#: model -> reason. The ratchet: entries only leave this table.
EXCEPTIONS: dict[str, str] = {}

#: model -> reason; arbitrary_types_allowed is allowed only here (shrink-only).
ARBITRARY_TYPES: dict[str, str] = {
    "spectrafit.fitting.area_ratio._Linear": "holds the NumPy gradient of a ratio",
    "spectrafit.project.tiers.RawSignal": "holds frozen NumPy arrays (array holder)",
    "spectrafit.project.tiers.PreparedSignal": "holds frozen NumPy arrays (array holder)",
    "spectrafit.assess.series.clustering.KMeansResult": "holds NumPy arrays",
    "spectrafit.assess.series.principal_components.PcaResult": "holds NumPy arrays",
    "spectrafit.assess.series.rotation.VarimaxResult": "holds NumPy arrays",
    "spectrafit.fitting.autocorrelation.Misfit": "holds NumPy arrays",
    "spectrafit.mcp._generator.GeneratedTool": "holds the handler callable for FastMCP",
    "spectrafit.mcp._resources.ResourceSpec": "holds the reader callable for FastMCP",
    "spectrafit.mcp._resources.TemplateSpec": "holds the reader callable for FastMCP",
    "spectrafit.modules.mossbauer_sites._Frame": "holds the NumPy arrays of a fit",
    "spectrafit.modules.rixs_map._Lines": "holds the NumPy arrays of a cut",
    "spectrafit.modules.rixs_map._Shares": "holds the NumPy arrays of a regrid",
    "spectrafit.prep.regrid.BlockMean2D": "holds the NumPy arrays of block_mean_2d",
    "spectrafit.project.maps.SignalMap": "holds frozen NumPy arrays",
    "spectrafit.project.promote_display.PromoteView": "holds the approve anywidget",
    "spectrafit.reading.detector_map._Repeats": "holds the NumPy arrays of a table",
}

STRICT = (
    "spectrafit.schema.io.Envelope",
    "spectrafit.schema.version.SchemaVer",
)


def _models() -> dict[str, type[BaseModel]]:
    found: dict[str, type[BaseModel]] = {}
    for info in pkgutil.walk_packages(spectrafit.__path__, prefix="spectrafit."):
        if info.name.endswith("__main__"):
            continue
        module = importlib.import_module(info.name)
        for _, value in inspect.getmembers(module, inspect.isclass):
            if issubclass(value, BaseModel) and value.__module__ == info.name:
                found[f"{info.name}.{value.__qualname__}"] = value
    return found


def _complies(model: type[BaseModel]) -> bool:
    config = model.model_config
    return config.get("frozen") is True and config.get("extra") == "forbid"


def test_every_model_is_frozen_and_forbids_extra_keys() -> None:
    offenders = sorted(
        name for name, model in _models().items() if name not in EXCEPTIONS and not _complies(model)
    )
    assert offenders == []


def test_exceptions_are_still_needed() -> None:
    models = _models()
    stale = sorted(name for name in EXCEPTIONS if name not in models or _complies(models[name]))
    assert stale == []


@pytest.mark.parametrize("name", STRICT)
def test_stored_envelopes_are_strict(name: str) -> None:
    assert _models()[name].model_config.get("strict") is True


def test_arbitrary_types_only_where_listed() -> None:
    models = _models()
    using = {
        name
        for name, model in models.items()
        if model.model_config.get("arbitrary_types_allowed") is True
    }
    declared = {
        name
        for name in using
        if any(
            f"{base.__module__}.{base.__qualname__}" in ARBITRARY_TYPES
            for base in models[name].__mro__
        )
    }
    assert using == declared, sorted(using - declared)
    assert set(ARBITRARY_TYPES) <= set(models)


def test_arbitrary_types_entries_are_still_needed() -> None:
    models = _models()
    stale = sorted(
        name
        for name in ARBITRARY_TYPES
        if models[name].model_config.get("arbitrary_types_allowed") is not True
    )
    assert stale == []


#: FitResult-graph model -> reason it does not yet revalidate instances. The
#: ratchet: entries only leave this table.
NOT_REVALIDATED: dict[str, str] = {}

#: Classes the walk must reach, so that it cannot pass by visiting nothing.
REACHED = (
    "spectrafit.fitting.types.FitData",
    "spectrafit.fitting.types.StationarityWarning",
    "spectrafit.model.components.GaussianPeak",
    "spectrafit.model.components.ParameterSpec",
    "spectrafit.project.uncertainty.Covariance",
    "spectrafit.project.uncertainty.UncertaintyResult",
)


def _model_classes(annotation: object) -> set[type[BaseModel]]:
    """Return the model classes an annotation names, at any depth.

    A PEP 695 alias is read through its value, so a component union reached through a
    ``type`` statement is walked too; arguments that are not types (``Literal`` values) are
    skipped.

    Args:
        annotation (object): A field annotation, or one of its arguments.

    Returns:
        set[type[BaseModel]]: Every model class named, nested ones included.
    """
    if isinstance(annotation, TypeAliasType):
        return _model_classes(annotation.__value__)
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return {annotation}
    found: set[type[BaseModel]] = set()
    for argument in get_args(annotation):
        found |= _model_classes(argument)
    return found


def _graph(root: type[BaseModel]) -> dict[str, type[BaseModel]]:
    """Return every model reachable from ``root`` through its fields, ``root`` included.

    Args:
        root (type[BaseModel]): The model the walk starts at.

    Returns:
        dict[str, type[BaseModel]]: Qualified name to model class.
    """
    seen: dict[str, type[BaseModel]] = {}
    todo = [root]
    while todo:
        model = todo.pop()
        name = f"{model.__module__}.{model.__qualname__}"
        if name in seen:
            continue
        seen[name] = model
        for field in model.model_fields.values():
            todo.extend(_model_classes(field.annotation))
    return seen


def _revalidates(model: type[BaseModel]) -> bool:
    return model.model_config.get("revalidate_instances") == "always"


def test_the_fit_result_walk_reaches_the_whole_graph() -> None:
    graph = _graph(FitResult)
    assert set(REACHED) <= set(graph), sorted(set(REACHED) - set(graph))


def test_every_model_of_the_fit_result_graph_revalidates_instances() -> None:
    offenders = sorted(
        name
        for name, model in _graph(FitResult).items()
        if name not in NOT_REVALIDATED and not _revalidates(model)
    )
    assert offenders == []


def test_not_revalidated_entries_are_still_needed() -> None:
    graph = _graph(FitResult)
    stale = sorted(
        name for name in NOT_REVALIDATED if name not in graph or _revalidates(graph[name])
    )
    assert stale == []
