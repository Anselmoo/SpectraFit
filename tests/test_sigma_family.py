"""Store and report share one sigma type family, `ShownUncertainty`.

The family lives in `spectrafit.project`. A stored document and a report hold the same classes, so
a sigma that is copied from one to the other keeps its type; the report package adds none.
"""

import importlib
import pkgutil
from typing import TypeAliasType, get_args

import pytest
from pydantic import BaseModel, TypeAdapter

import spectrafit.report
from spectrafit.project.numbers import (
    NotGiven,
    ShownUncertainty,
    StatedSigma,
    format_value,
)
from spectrafit.project.tiers import PriorKnowledge
from spectrafit.project.uncertainty import NoSigma, Sigma
from spectrafit.report.model import DerivedRow, ValidationRow

FAMILY = {Sigma, NoSigma, StatedSigma, NotGiven}
TAGS = {"sigma", "no_sigma", "stated_sigma", "not_given"}


def _classes(annotation: object) -> set[type]:
    """Collect the classes an annotation admits, through aliases, unions and `Annotated`.

    Args:
        annotation (object): A field annotation.

    Returns:
        set[type]: The classes at its leaves.
    """
    if isinstance(annotation, TypeAliasType):
        return _classes(annotation.__value__)
    if isinstance(annotation, type):
        return {annotation}
    return {cls for part in get_args(annotation) for cls in _classes(part)}


def _report_models() -> set[type[BaseModel]]:
    """Collect every model class defined in a module of `spectrafit.report`.

    Returns:
        set[type[BaseModel]]: The classes whose module is the one they are found in.
    """
    package = spectrafit.report
    names = [
        info.name for info in pkgutil.walk_packages(package.__path__, prefix=f"{package.__name__}.")
    ]
    return {
        value
        for name in names
        for value in vars(importlib.import_module(name)).values()
        if isinstance(value, type) and issubclass(value, BaseModel) and value.__module__ == name
    }


def test_the_formatter_takes_the_whole_family_and_nothing_else() -> None:
    assert _classes(ShownUncertainty) == FAMILY
    assert format_value.__annotations__["uncertainty"] is ShownUncertainty


def test_a_sigma_without_a_method_is_the_same_class_in_the_store_and_in_the_report() -> None:
    assert _classes(PriorKnowledge.model_fields["sigma"].annotation) == {StatedSigma}
    assert _classes(ValidationRow.model_fields["sigma"].annotation) == {StatedSigma, NoSigma}
    assert _classes(DerivedRow.model_fields["sigma"].annotation) == {Sigma, NoSigma}


@pytest.mark.structural
def test_the_report_package_defines_no_sigma_type_of_its_own() -> None:
    models = _report_models()
    assert ValidationRow in models
    own = {
        model
        for model in models
        if (kind := model.model_fields.get("kind")) is not None and kind.default in TAGS
    }
    assert own == set()


@pytest.mark.parametrize(
    ("uncertainty", "sigma", "note"),
    [
        (Sigma(value=0.0987, method="engine_covariance"), "0.099", None),
        (StatedSigma(value=0.0987), "0.099", None),
        (NoSigma(reason="zero_sigma"), None, "\u03c3 not available: zero_sigma"),
        (NotGiven(), None, "\u03c3 not available: not_given"),
    ],
    ids=["sigma", "stated", "none", "not_given"],
)
def test_every_member_formats_and_survives_json(
    uncertainty: ShownUncertainty, sigma: str | None, note: str | None
) -> None:
    shown = format_value(23.4567, uncertainty)
    assert (shown.sigma, shown.note) == (sigma, note)
    adapter: TypeAdapter[ShownUncertainty] = TypeAdapter(ShownUncertainty)
    assert adapter.validate_json(adapter.dump_json(uncertainty)) == uncertainty
