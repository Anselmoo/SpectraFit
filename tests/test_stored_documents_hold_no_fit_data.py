"""No stored record copies the data of a fit; its source and mask are read back."""

import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Annotated, ClassVar, Literal, TypeAliasType, get_args, get_origin

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import BaseModel, ConfigDict
from tests.longhand_project import MODEL, make_project

import spectrafit as sf
from spectrafit.fitting import FitData, FitResult
from spectrafit.fitting.fit_step import Fit
from spectrafit.fitting.run import fit_data_from_signal
from spectrafit.prep.mask import Mask, Ranges, XRange
from spectrafit.project import REGISTRY, ObjectStore, content_hash
from spectrafit.project.recipe import document_of
from spectrafit.project.registry import STORED_TYPES
from spectrafit.project.tiers import ModelledResult, OperationRef, PreparedSignal
from spectrafit.schema import Document, SchemaVer
from spectrafit.steps import registered_steps

STORED: tuple[type[BaseModel], ...] = (
    *STORED_TYPES.types(),
    *(step for step in registered_steps() if step.effect != "view"),
)
"""What a project keeps: the documents, and the parameters of each recorded step, as plain JSON. A
view is never recorded and makes no document."""


def _inside(annotation: object, seen: set[int]) -> Iterator[type[BaseModel]]:
    """Yield every model a type expression reaches, at any depth.

    Args:
        annotation (object): A type expression.
        seen (set[int]): The ids of the models and aliases visited already.

    Yields:
        type[BaseModel]: Each model once.
    """
    origin = get_origin(annotation)
    target = annotation if origin is None else origin
    if origin is Literal or id(target) in seen:
        return
    if isinstance(target, TypeAliasType):
        seen.add(id(target))
        yield from _inside(target.__value__, seen)
    elif isinstance(target, type) and issubclass(target, BaseModel):
        seen.add(id(target))
        yield target
        for field in target.model_fields.values():
            yield from _inside(field.annotation, seen)
    arguments = get_args(annotation)
    for argument in arguments[:1] if origin is Annotated else arguments:
        yield from _inside(argument, seen)


def holds_fit_data(model: type[BaseModel]) -> bool:
    """Tell whether a model can hold `FitData`, or a subclass of it, at any depth.

    Args:
        model (type[BaseModel]): The model.

    Returns:
        bool: True if it can.
    """
    return any(issubclass(found, FitData) for found in _inside(model, set()))


@pytest.mark.parametrize("model", STORED, ids=lambda model: model.__name__)
def test_no_stored_type_holds_fit_data(model: type[BaseModel]) -> None:
    assert not holds_fit_data(model)


def test_only_a_view_takes_fit_data_from_its_caller() -> None:
    """A caller without a stored signal may send its data; nothing of it is kept."""
    assert [step.kind for step in registered_steps() if holds_fit_data(step)] == ["build_report"]


class _Deep(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    data: Annotated[FitData | None, "a copy"] = None


type _Wrapped = dict[str, tuple[_Deep, ...]]


class _Copying(Document):
    DOC_TYPE: ClassVar[str] = "copying"
    SCHEMA_VERSION: ClassVar[SchemaVer] = SchemaVer(model=1, revision=0, addition=0)

    runs: _Wrapped


@pytest.mark.parametrize("model", [_Copying, _Deep, FitData], ids=lambda model: model.__name__)
def test_a_planted_copy_of_the_fit_data_is_found(model: type[BaseModel]) -> None:
    assert holds_fit_data(model)


def test_the_exact_data_of_a_fit_are_read_back_from_its_stored_record(tmp_path: Path) -> None:
    """The record names its signal; the mask and every value come from that stored signal alone.

    So the record needs no mask of its own: a mask is a step, and a signal with another mask has
    another content id.
    """
    made = make_project(tmp_path)
    project = sf.open_project(made.root)
    source = content_hash(made.prepared)
    mask = Mask(
        source=source, methods=(Ranges(ranges=(XRange(lo=7108.0, hi=7110.0),)),), reason="glitch"
    )
    workspace, output = project.workspace.run(mask)
    masked = document_of(output)
    assert isinstance(masked, PreparedSignal)
    fit = Fit(source=content_hash(masked), model=MODEL)
    workspace, result = workspace.run(fit)
    assert isinstance(result, FitResult)
    assert result.result_id is not None
    project.replace_workspace(workspace)
    sf.commit(target=result.result_id, project=project)
    assert project.runs.entries()[-1].status == "stored"

    fresh = sf.open_project(made.root).store
    record = fresh.get(ModelledResult, result.result_id, REGISTRY).document
    (parent,) = record.parents
    signal = fresh.get(PreparedSignal, parent, REGISTRY).document
    read = fit_data_from_signal(signal)
    assert read.masked == masked.masked
    assert len(read.masked) == int(np.sum((masked.axis >= 7108.0) & (masked.axis <= 7110.0)))
    assert read == result.request.data


@given(positions=st.sets(st.integers(min_value=0, max_value=20)))
@settings(deadline=None)
def test_every_mask_comes_back_from_the_store_exactly(positions: set[int]) -> None:
    made = PreparedSignal(
        parents=("sha256:" + "11" * 32,),
        axis=[float(i) for i in range(21)],
        values=[i / 3 for i in range(21)],
        axis_unit="eV",
        value_unit="1",
        masked=tuple(sorted(positions)),
        operation=OperationRef(name="mask", digest="sha256:" + "22" * 32),
    )
    with tempfile.TemporaryDirectory() as folder:
        store = ObjectStore(root=Path(folder))
        back = store.get(PreparedSignal, store.put(made), REGISTRY).document
    assert fit_data_from_signal(back) == fit_data_from_signal(made)
    assert fit_data_from_signal(back).masked == tuple(sorted(positions))
