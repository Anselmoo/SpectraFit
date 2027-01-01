"""The recipe of a notebook is read from the lineage of the data passed to ``sf.fit``.

The functions of the notebook compute at once and return a signal with its values; the
lineage travels with the documents, so the recipe of a fit is read back from its input and
needs no declaration. The same steps written as TOML tables, with no run and no lineage, make
the same step list, so the same recipe hash (the content id of the step list).
"""

import hashlib
from typing import Final

import numpy as np
from tests.prep_signals import raw

import spectrafit as sf
from spectrafit.model.components import FitModel, GaussianPeak, LinearBackground, ParameterSpec
from spectrafit.prep.despike import Hampel
from spectrafit.prep.mask import ValueRange
from spectrafit.prep.regrid import BinFactor
from spectrafit.prep.smooth import MovingAverage
from spectrafit.prep.union import load_step_toml
from spectrafit.project.hashing import NUMERICS_EPOCH, content_hash
from spectrafit.project.recipe import Lineage, input_fields, lineage_of
from spectrafit.project.replay_artefact import step_list_of
from spectrafit.project.session import ProjectSession
from spectrafit.project.step_list import (
    RawEntry,
    ReplayStepList,
    StepBinding,
    StepEntry,
    StepNode,
    node_digests,
)
from spectrafit.project.tiers import PreparedSignal

MODEL: Final = FitModel(
    components=(
        GaussianPeak(
            id="g",
            amplitude=ParameterSpec(value=2.0),
            center=ParameterSpec(value=40.0),
            sigma=ParameterSpec(value=8.0),
        ),
        LinearBackground(
            id="bg", slope=ParameterSpec(value=0.0), intercept=ParameterSpec(value=0.0)
        ),
    )
)
SOURCE: Final = "sha256:" + "00" * 32
"""A stand-in id for the ``source`` key of a TOML table: an input, so it is not a parameter."""

TABLES: Final = (
    (
        'step = "mask"\nsource = "{s}"\nreason = "clip"\n'
        '[[methods]]\nmethod = "value_range"\nhi = 9.0\n'
    ),
    'step = "smooth"\nsource = "{s}"\n[method]\nmethod = "moving_average"\nwindow = 5\n',
    'step = "despike"\nsource = "{s}"\n[method]\nmethod = "hampel"\nwindow_x = 10.0\n',
    (
        'step = "regrid"\nsource = "{s}"\nmethod = "bin_mean"\n'
        '[target]\nkind = "factor"\nfactor = [2]\n'
    ),
)
"""The four steps of the notebook below, written as TOML tables."""


def _raw_entry() -> RawEntry:
    return RawEntry(
        file="scan.dat",
        source_path="raw/scan.dat",
        reader="columns",
        options={},
        signal=0,
        sha256=hashlib.sha256(b"scan").hexdigest(),
    )


def _list_from_toml() -> ReplayStepList:
    """Write the step list of the four TOML tables: each reads the step before it.

    Returns:
        ReplayStepList: The list the tables mean, built from them alone: no run, no lineage.
    """
    entries: list[StepEntry] = []
    for position, text in enumerate(TABLES):
        step = load_step_toml(text.format(s=SOURCE))
        node = (
            StepNode(origin="raw", index=0)
            if position == 0
            else StepNode(origin="step", index=position - 1)
        )
        entries.append(
            StepEntry(
                kind=step.kind,
                parameters=step.model_dump(mode="json", exclude=set(input_fields(type(step)))),
                inputs=(StepBinding(field="source", many=False, nodes=(node,)),),
            )
        )
    return ReplayStepList(epoch=NUMERICS_EPOCH, raw=(_raw_entry(),), steps=tuple(entries))


def _check_computed_at_once(signal: PreparedSignal, content_id: str, source: str) -> str:
    """Require a call's return to be a signal with values, made now, and name its id.

    Args:
        signal (PreparedSignal): What a notebook function returned.
        content_id (str): The id the function reported for it.
        source (str): The id of the signal it was given.

    Returns:
        str: The content id of the returned signal.
    """
    assert signal.values.size > 0
    assert np.isfinite(signal.values).all()
    assert signal.parents == (source,)
    assert content_id == content_hash(signal)
    return content_id


def test_the_recipe_is_read_from_the_lineage_of_the_fit_input(mcp_project: ProjectSession) -> None:
    """Four notebook calls and ``sf.fit``: the lineage of the fit input is the TOML recipe."""
    x = np.arange(80.0)
    values = 6.0 * np.exp(-0.5 * ((x - 40.0) / 8.0) ** 2) + np.random.default_rng(3).normal(
        0, 0.2, 80
    )
    scan_id = mcp_project.store.put(raw(x, values, axis_unit="eV"))
    session = mcp_project

    c1 = sf.mask(source=scan_id, methods=(ValueRange(hi=9.0),), reason="clip", project=session)
    id1 = _check_computed_at_once(c1.signal, c1.content_id, scan_id)
    c2 = sf.smooth(source=id1, method=MovingAverage(window=5), project=session)
    id2 = _check_computed_at_once(c2.signal, c2.content_id, id1)
    c3 = sf.despike(source=id2, method=Hampel(window_x=10.0), project=session)
    id3 = _check_computed_at_once(c3.signal, c3.content_id, id2)
    c4 = sf.regrid(source=id3, method="bin_mean", target=BinFactor(factor=(2,)), project=session)
    id4 = _check_computed_at_once(c4.signal, c4.content_id, id3)
    result = sf.fit(source=id4, model=MODEL, project=session)

    assert result.result is not None
    assert result.result.parents == (id4,)
    lineage = lineage_of(session.fetch(result.result.parents[0]), session.workspace)
    assert isinstance(lineage, Lineage)
    assert [step.kind for step in lineage.recipe.steps] == ["mask", "smooth", "despike", "regrid"]
    from_lineage = step_list_of(lineage.recipe, (_raw_entry(),))
    from_toml = _list_from_toml()
    assert content_hash(from_lineage) == content_hash(from_toml)
    assert node_digests(from_lineage) == node_digests(from_toml)
    assert len(set(node_digests(from_toml))) == len(TABLES)


def test_a_different_parameter_in_the_toml_is_a_different_recipe_hash() -> None:
    """The comparison can fail: one changed table gives another hash."""
    plain = _list_from_toml()
    changed = load_step_toml(TABLES[1].format(s=SOURCE).replace("window = 5", "window = 7"))
    smooth = plain.steps[1].model_copy(
        update={
            "parameters": changed.model_dump(mode="json", exclude=set(input_fields(type(changed))))
        }
    )
    other = plain.model_copy(update={"steps": (plain.steps[0], smooth, *plain.steps[2:])})
    assert content_hash(other) != content_hash(plain)
