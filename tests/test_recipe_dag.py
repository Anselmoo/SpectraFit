"""The recipe-DAG contract as tests: each rule has a planted violation that fails.

Rules covered: the node digest comes from the stored list alone; names are stored, never re-derived
after an edit; names survive a fresh process; handlers are typed, with no ``Callable[..., X]``.
Names live only in the step list: no name file, no session name; a rebuilt lineage takes them from
the committed list by node digest (`step_list_of`).
"""

import ast
import hashlib
import json
import re
import typing
from pathlib import Path
from typing import ClassVar, Final, override

import numpy as np
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st
from pydantic import BaseModel, JsonValue, ValidationError
from tests import test_coverage_gate_golden as coverage_golden
from tests import test_known_defects as known_defects
from tests.replay_chain import build_chain
from tests.test_end_to_end_fit import FIXTURE as END_TO_END
from tests.test_end_to_end_fit import _model as end_to_end_model
from tests.test_end_to_end_fit import _read as read_end_to_end

import spectrafit as sf
from spectrafit.errors import StoreError
from spectrafit.fitting import FitRequest, TrfSettings
from spectrafit.fitting.fit_step import Fit
from spectrafit.fitting.run import fit_data_from_signal
from spectrafit.fitting.types import FitResult
from spectrafit.mcp._adapter import _is_view
from spectrafit.mcp._generator import generate_tools
from spectrafit.model.components import FitModel, GaussianPeak, LinearBackground, ParameterSpec
from spectrafit.prep.base import PrepPreview, ReportedPreview
from spectrafit.prep.interpolation import UniformAxis
from spectrafit.prep.mask import Mask, ValueRange
from spectrafit.prep.merge import Merge
from spectrafit.prep.regrid import Regrid
from spectrafit.prep.smooth import MovingAverage, Smooth
from spectrafit.prep.union import PrepStepSpec
from spectrafit.project import REGISTRY
from spectrafit.project.approval import ApprovalGate
from spectrafit.project.commit import commit_result
from spectrafit.project.hashing import content_hash
from spectrafit.project.ledger import RunLedger
from spectrafit.project.recipe import (
    BrokenLineage,
    Lineage,
    LineageError,
    PlanStore,
    Recipe,
    RecipeRoot,
    RecipeStep,
    Workspace,
    document_of,
    lineage_of,
)
from spectrafit.project.replay_artefact import (
    ReplayArtefactError,
    load_step_list,
    recipe_of,
    step_list_of,
)
from spectrafit.project.session import ProjectSession, init_project, open_project
from spectrafit.project.step_list import (
    FitEntry,
    RawEntry,
    ReplayStepList,
    StepBinding,
    StepEntry,
    StepNode,
    effective_names,
    insert_step,
    node_digests,
    rename_step,
    resolve_factor,
)
from spectrafit.project.store import ObjectStore
from spectrafit.project.tiers import RawSignal, SourceFile
from spectrafit.reading.columns import ColumnsOptions, TableFormat
from spectrafit.schema import Document, SchemaError, SchemaVer, canonical_json, dump_envelope
from spectrafit.steps import (
    STEP_NAME_PATTERN,
    Door,
    FetchDocument,
    Step,
    StepOutputError,
    Unit,
    output_annotation_problem,
    registered_steps,
    run_step,
)
from spectrafit.steps.paths import PathPolicy, ProjectPath
from tools import numerics_golden

GOLDEN_1_0_2: Final = Path(__file__).parent / "golden" / "replay" / "step_list-1-0-2.json"
GOLDEN_1_0_0: Final = Path(__file__).parent / "golden" / "project" / "replay_step_list.json"
SRC: Final = Path(__file__).resolve().parents[1] / "src" / "spectrafit"

GOLDEN_NODE_DIGESTS: Final = (
    "5720af05e305ab1daeacae95e9baf5bd20be12083226f916434e6831dee0b3e8",
    "e5f6b660dd494f4caab7cccfc17aea728cbc47116ad26365817745112f3c1e2c",
    "f00b4d9c078016c588d036ed5aa7d7a0ea28d748e76b4ed809f29eab79b9729b",
    "1e6fd7ad1d892bfbedeff7be70c60e7f8d68ffeb48ca7c53699d2903862d9d73",
    "b79f7642272a3c94af3f13a9e86bd14a873fa1b6e0f673b609206031fe5b5780",
)
"""Node digests of the 1-0-2 golden; a change of the preimage moves them.

Re-pinned when ``source_path`` entered the raw preimage, and when the golden was regenerated
for `NUMERICS_EPOCH` 2, 3, 4, 5 and 6 (the epoch and the reader's table caps are in the preimage).
"""


def _golden() -> ReplayStepList:
    return load_step_list(GOLDEN_1_0_2.read_bytes())


def _raw(file: str, sha: str = "ab", signal: int = 0) -> RawEntry:
    return RawEntry(
        file=file, source_path=file, reader="columns", options={}, signal=signal, sha256=sha * 32
    )


def _entry(kind: str, nodes: tuple[StepNode, ...], name: str | None = None) -> StepEntry:
    binding = StepBinding(field="source", many=False, nodes=nodes)
    if name is None:
        return StepEntry(kind=kind, parameters={"w": 1}, inputs=(binding,))
    return StepEntry(kind=kind, parameters={"w": 1}, inputs=(binding,), name=name)


def _raw_node(index: int = 0) -> tuple[StepNode, ...]:
    return (StepNode(origin="raw", index=index),)


def _step_node(index: int) -> tuple[StepNode, ...]:
    return (StepNode(origin="step", index=index),)


def test_the_golden_has_its_node_digests_with_no_raw_file_present() -> None:
    """Every node of a stored list has its own hash, from the list alone."""
    assert node_digests(_golden()) == GOLDEN_NODE_DIGESTS


def test_the_node_digest_preimage_is_the_documented_one() -> None:
    golden = _golden()
    raw = golden.raw[0]
    raw_value: dict[str, JsonValue] = {
        "sha256": raw.sha256,
        "source_path": raw.source_path,
        "reader": raw.reader,
        "options": raw.options,
        "signal": raw.signal,
    }
    raw_digest = hashlib.sha256(b"spectrafit/node/raw/v1\n" + canonical_json(raw_value))
    step = golden.steps[0]
    value: dict[str, JsonValue] = {
        "epoch": golden.epoch,
        "kind": step.kind,
        "parameters": step.parameters,
        "inputs": [{"field": "source", "many": False, "producers": [raw_digest.hexdigest()]}],
    }
    digest = hashlib.sha256(b"spectrafit/node/v1\n" + canonical_json(value)).hexdigest()
    assert node_digests(golden)[0] == digest


def test_a_node_digest_ignores_the_catalog_path_and_names_and_follows_what_is_read() -> None:
    base = ReplayStepList(epoch=1, raw=(_raw("a.dat"),), steps=(_entry("smooth", _raw_node()),))
    moved = ReplayStepList(
        epoch=1, raw=(base.raw[0].model_copy(update={"file": "b/c.dat"}),), steps=base.steps
    )
    named = ReplayStepList(epoch=1, raw=base.raw, steps=(_entry("smooth", _raw_node(), "pre"),))
    other_source = ReplayStepList(epoch=1, raw=(_raw("b/c.dat"),), steps=base.steps)
    other_signal = ReplayStepList(epoch=1, raw=(_raw("a.dat", signal=1),), steps=base.steps)
    other_file = ReplayStepList(epoch=1, raw=(_raw("a.dat", sha="cd"),), steps=base.steps)
    other_epoch = ReplayStepList(epoch=2, raw=base.raw, steps=base.steps)
    assert node_digests(moved) == node_digests(base)
    assert node_digests(named) == node_digests(base)
    assert node_digests(other_source) != node_digests(base)  # source_path is in the raw id
    assert node_digests(other_signal) != node_digests(base)
    assert node_digests(other_file) != node_digests(base)
    assert node_digests(other_epoch) != node_digests(base)


def test_the_source_path_is_in_the_raw_content_id_and_the_catalog_path_is_not_stored() -> None:
    """Why `source_path` enters the raw node digest: equal digest must mean equal raw id."""
    raw = _raw_signal()
    moved = raw.model_copy(update={"source": raw.source.model_copy(update={"path": "b/fe.dat"})})
    assert content_hash(moved) != content_hash(raw)
    assert "file" not in RawSignal.model_fields


def _unique_nodes(step_list: ReplayStepList) -> bool:
    """Decide by structure alone whether a list holds two equal raw entries or steps.

    The oracle for the duplicate property: a raw entry is what it reads (all but ``file``), a
    step is its kind, parameters and the keys of its producers, recursively.

    Returns:
        bool: True if no two raw entries and no two steps are equal nodes.
    """
    raw_keys = [
        canonical_json(entry.model_dump(mode="json", exclude={"file"})) for entry in step_list.raw
    ]
    step_keys: list[bytes] = []
    for step in step_list.steps:
        value: JsonValue = [
            step.kind,
            step.parameters,
            [
                [
                    binding.field,
                    binding.many,
                    [
                        (raw_keys if n.origin == "raw" else step_keys)[n.index].decode()
                        for n in binding.nodes
                    ],
                ]
                for binding in step.inputs
            ],
        ]
        step_keys.append(canonical_json(value))
    return len(set(raw_keys)) == len(raw_keys) and len(set(step_keys)) == len(step_keys)


def test_a_list_with_two_equal_nodes_is_refused() -> None:
    raw = (_raw("a.dat"),)
    with pytest.raises(ValidationError, match="steps 0 and 1 are the same node"):
        ReplayStepList(
            epoch=1,
            raw=raw,
            steps=(_entry("smooth", _raw_node(), "a"), _entry("smooth", _raw_node(), "b")),
        )
    twin = raw[0].model_copy(update={"file": "copy/a.dat"})
    with pytest.raises(ValidationError, match="raw entries 0 and 1 read the same signal"):
        ReplayStepList(
            epoch=1,
            raw=(raw[0], twin),
            steps=(
                _entry("smooth", _raw_node(0), "a"),
                _entry("smooth", _raw_node(1), "b"),
            ),
        )
    # a list older than 1-0-2 has no file hash: there the catalog file names the bytes
    unhashed = tuple(
        RawEntry(file=f, source_path="a.dat", reader="columns", options={}, signal=0)
        for f in ("a.dat", "a.dat", "b.dat")
    )
    with pytest.raises(ValidationError, match="raw entries 0 and 1 read the same signal"):
        ReplayStepList(
            epoch=1,
            raw=unhashed[:2],
            steps=(_entry("smooth", _raw_node(0), "a"), _entry("smooth", _raw_node(1), "b")),
        )
    two_files = ReplayStepList(
        epoch=1,
        raw=(unhashed[0], unhashed[2]),
        steps=(_entry("smooth", _raw_node(0), "a"), _entry("smooth", _raw_node(1), "b")),
    )
    assert len(two_files.raw) == 2


def test_two_numbers_that_write_alike_make_one_node() -> None:
    """``1`` and ``1.0`` write the same canonical bytes, so they are one node."""
    raw = (_raw("a.dat"),)
    one = _entry("smooth", _raw_node(), "a")
    other = one.model_copy(update={"parameters": {"w": 1.0}, "name": "b"})
    with pytest.raises(ValidationError, match="steps 0 and 1 are the same node"):
        ReplayStepList(epoch=1, raw=raw, steps=(one, other))


def test_an_unwritable_value_is_left_to_the_writer_by_the_twin_check() -> None:
    """A value with no canonical form neither crashes nor joins a twin check."""
    raw = (_raw("a.dat"),)
    for value in (float("nan"), 2**53):
        one = _entry("smooth", _raw_node(), "a").model_copy(update={"parameters": {"w": value}})
        twin = one.model_copy(update={"name": "b"})
        built = ReplayStepList(epoch=1, raw=raw, steps=(one, twin))
        assert len(built.steps) == 2
        with pytest.raises(SchemaError):
            dump_envelope(built)


@st.composite
def _lists_maybe_with_twins(draw: st.DrawFn) -> tuple[tuple[RawEntry, ...], tuple[StepEntry, ...]]:
    """Draw raw entries and steps from small pools, so equal nodes are common.

    Returns:
        tuple[tuple[RawEntry, ...], tuple[StepEntry, ...]]: The parts of a list, maybe invalid.
    """
    shas = draw(st.lists(st.sampled_from(("ab", "cd")), min_size=1, max_size=3))
    raw = tuple(_raw(f"s/{i}.dat", sha=sha) for i, sha in enumerate(shas))
    raw = tuple(
        entry.model_copy(update={"source_path": "same.dat"}) if draw(st.booleans()) else entry
        for entry in raw
    )
    steps: list[StepEntry] = []
    for number in range(draw(st.integers(min_value=1, max_value=5))):
        if number > 0 and draw(st.booleans()):
            node = StepNode(origin="step", index=draw(st.integers(0, number - 1)))
        else:
            node = StepNode(origin="raw", index=draw(st.integers(0, len(raw) - 1)))
        binding = StepBinding(field="source", many=False, nodes=(node,))
        parameters: dict[str, JsonValue] = {"w": draw(st.sampled_from((1, 2, 1.0, 2.5)))}
        steps.append(
            StepEntry(kind="smooth", parameters=parameters, inputs=(binding,), name=f"s{number}")
        )
    return raw, tuple(steps)


@settings(max_examples=300, deadline=None)
@given(parts=_lists_maybe_with_twins())
def test_a_list_is_refused_exactly_when_two_nodes_are_equal_and_else_has_unique_digests(
    parts: tuple[tuple[RawEntry, ...], tuple[StepEntry, ...]],
) -> None:
    """The property draws twins; refused iff the oracle finds one, else unique digests."""
    raw, steps = parts
    read = {n.index for step in steps for b in step.inputs for n in b.nodes if n.origin == "raw"}
    assume(read == set(range(len(raw))))  # an unread raw entry is refused for another reason
    if not _unique_nodes(ReplayStepList.model_construct(epoch=1, raw=raw, steps=steps)):
        with pytest.raises(ValidationError, match=r"the same node|read the same signal"):
            ReplayStepList(epoch=1, raw=raw, steps=steps)
        return
    step_list = ReplayStepList(epoch=1, raw=raw, steps=steps)
    assert _unique_nodes(step_list)
    digests = node_digests(step_list)
    assert len(set(digests)) == len(digests)


def test_a_node_digest_follows_its_producers() -> None:
    first = _entry("smooth", _raw_node())
    second = _entry("regrid", _step_node(0))
    changed = first.model_copy(update={"parameters": {"w": 3}})
    base = ReplayStepList(epoch=1, raw=(_raw("a.dat"),), steps=(first, second))
    upstream = ReplayStepList(epoch=1, raw=base.raw, steps=(changed, second))
    assert node_digests(upstream)[1] != node_digests(base)[1]


def test_a_list_without_file_hashes_has_no_node_digest() -> None:
    old = load_step_list(GOLDEN_1_0_0.read_bytes())
    with pytest.raises(ValueError, match="raw entry 0 has no sha256"):
        node_digests(old)


def test_a_list_older_than_1_0_3_reads_with_derived_names() -> None:
    assert effective_names(_golden()) == ("smooth_1", "regrid_1", "smooth_2", "regrid_2", "merge")


def test_a_1_0_3_list_that_leaves_a_repeated_kind_unnamed_is_refused() -> None:
    golden = _golden()
    as_1_0_2 = dump_envelope(golden, version=SchemaVer.parse("1-0-2"), registry=REGISTRY)
    assert load_step_list(as_1_0_2) == golden
    with pytest.raises(ReplayArtefactError, match=re.escape("steps [0, 1, 2, 3] repeat a kind")):
        load_step_list(dump_envelope(golden))


def test_names_are_unique_and_a_unique_kind_is_not_stored_as_its_name() -> None:
    raw = (_raw("a.dat"),)
    with pytest.raises(ValidationError, match="have the same name 'smooth_2'"):
        ReplayStepList(
            epoch=1,
            raw=raw,
            steps=(_entry("smooth", _raw_node(), "smooth_2"), _entry("smooth", _step_node(0))),
        )
    with pytest.raises(ValidationError, match="stores its kind 'smooth' as its name"):
        ReplayStepList(epoch=1, raw=raw, steps=(_entry("smooth", _raw_node(), "smooth"),))
    with pytest.raises(ValidationError, match="name is stored as null"):
        StepEntry(kind="smooth", parameters={}, inputs=(), name=None)
    with pytest.raises(ValidationError, match="String should match pattern"):
        _entry("smooth", _raw_node(), "pre__smooth")


def test_every_registered_kind_is_a_valid_step_name() -> None:
    assert all(re.fullmatch(STEP_NAME_PATTERN, cls.kind) for cls in registered_steps())


def test_the_first_writer_stores_the_derived_names_of_repeated_kinds(tmp_path: Path) -> None:
    written = _written(tmp_path)
    assert [step.name for step in written.steps] == ["smooth_1", None, "smooth_2"]
    assert load_step_list(dump_envelope(written)) == written


def test_an_insert_keeps_every_name_on_its_step() -> None:
    """Planted: positional derivation after the insert would move ``smooth_1`` to the new step."""
    legacy = ReplayStepList(
        epoch=1,
        raw=(_raw("a.dat"),),
        steps=(_entry("smooth", _raw_node()), _entry("smooth", _step_node(0))),
    )
    pre = _entry("smooth", _raw_node(), "pre").model_copy(update={"parameters": {"w": 7}})
    inserted = insert_step(legacy, 0, pre)
    assert effective_names(inserted) == ("pre", "smooth_1", "smooth_2")
    assert inserted.steps[1].name == "smooth_1"  # stored, so it cannot move
    assert inserted.steps[2].inputs[0].nodes == _step_node(1)  # still reads the same producer
    unstored = ReplayStepList(
        epoch=1,
        raw=inserted.raw,
        steps=tuple(
            StepEntry(kind=step.kind, parameters=step.parameters, inputs=step.inputs)
            for step in inserted.steps
        ),
    )
    assert effective_names(unstored)[1] == "smooth_2"  # what re-deriving would have done


def test_an_insert_refuses_what_would_break_an_edge_or_a_name() -> None:
    raw = (_raw("a.dat"),)
    one = ReplayStepList(epoch=1, raw=raw, steps=(_entry("smooth", _raw_node()),))
    with pytest.raises(ValueError, match="repeats; give it a name"):
        insert_step(one, 0, _entry("smooth", _raw_node()))
    with pytest.raises(ValueError, match="reads a step at or after its position"):
        insert_step(one, 0, _entry("regrid", _step_node(0)))
    with pytest.raises(ValueError, match=re.escape("outside 0..1")):
        insert_step(one, 2, _entry("regrid", _raw_node()))
    with pytest.raises(ValidationError, match="the same name 'smooth'"):
        insert_step(one, 1, _entry("smooth", _step_node(0), "smooth"))
    with pytest.raises(ValidationError, match="steps 0 and 1 are the same node"):
        insert_step(one, 1, _entry("smooth", _raw_node(), "twin"))
    golden = _golden()
    with pytest.raises(ValueError, match="drop expected"):
        insert_step(golden, 0, _entry("smooth", _raw_node(), "pre"))


def _edges(step_list: ReplayStepList) -> set[tuple[str, str, int, str]]:
    names = effective_names(step_list)
    found: set[tuple[str, str, int, str]] = set()
    for number, step in enumerate(step_list.steps):
        for binding in step.inputs:
            for slot, node in enumerate(binding.nodes):
                producer = names[node.index] if node.origin == "step" else f"raw:{node.index}"
                found.add((names[number], binding.field, slot, producer))
    return found


@st.composite
def _lists_and_inserts(draw: st.DrawFn) -> tuple[ReplayStepList, int, StepEntry]:
    """Draw a list (a merge of every raw entry, then smooths and regrids), a position, a step.

    Returns:
        tuple[ReplayStepList, int, StepEntry]: The list, the insert position and the new step.
    """
    n_raw = draw(st.integers(min_value=1, max_value=3))
    raw = tuple(_raw(f"s/{i}.dat", sha=f"{i:02x}") for i in range(n_raw))
    every_raw = tuple(StepNode(origin="raw", index=i) for i in range(n_raw))
    merge = StepBinding(field="sources", many=True, nodes=every_raw)
    steps: list[StepEntry] = [StepEntry(kind="merge", parameters={}, inputs=(merge,))]
    for number in range(1, draw(st.integers(min_value=1, max_value=6))):
        kind = draw(st.sampled_from(("smooth", "regrid")))
        if draw(st.booleans()):
            node = StepNode(origin="step", index=draw(st.integers(0, number - 1)))
        else:
            node = StepNode(origin="raw", index=draw(st.integers(0, n_raw - 1)))
        binding = StepBinding(field="source", many=False, nodes=(node,))
        steps.append(StepEntry(kind=kind, parameters={"w": number}, inputs=(binding,)))
    fitted = draw(st.lists(st.integers(0, len(steps) - 1), max_size=2))
    fits = tuple(FitEntry(input=StepNode(origin="step", index=i), request={"n": i}) for i in fitted)
    if fits:
        step_list = ReplayStepList(epoch=1, raw=raw, steps=tuple(steps), fits=fits)
    else:
        step_list = ReplayStepList(epoch=1, raw=raw, steps=tuple(steps))
    at = draw(st.integers(min_value=0, max_value=len(steps)))
    if at > 0 and draw(st.booleans()):
        node = StepNode(origin="step", index=draw(st.integers(0, at - 1)))
    else:
        node = StepNode(origin="raw", index=draw(st.integers(0, n_raw - 1)))
    binding = StepBinding(field="source", many=False, nodes=(node,))
    kind = draw(st.sampled_from(("smooth", "regrid")))
    entry = StepEntry(kind=kind, parameters={"w": 99}, inputs=(binding,), name="inserted")
    return step_list, at, entry


@settings(max_examples=200, deadline=None)
@given(case=_lists_and_inserts())
def test_an_insert_keeps_every_edge_fit_name_and_node_digest(
    case: tuple[ReplayStepList, int, StepEntry],
) -> None:
    """An insert adds the new step's edges and changes nothing else (property)."""
    step_list, at, entry = case
    after = insert_step(step_list, at, entry)
    names_before = effective_names(step_list)
    names_after = effective_names(after)
    old_positions = [i if i < at else i + 1 for i in range(len(step_list.steps))]
    assert [names_after[i] for i in old_positions] == list(names_before)
    new_edges = {edge for edge in _edges(after) if edge[0] == "inserted"}
    assert _edges(after) - new_edges == _edges(step_list)
    for old, new in zip(step_list.fits, after.fits, strict=True):
        before_name = names_before[old.input.index]
        assert names_after[new.input.index] == before_name
    digests_before = node_digests(step_list)
    digests_after = node_digests(after)
    assert [digests_after[i] for i in old_positions] == list(digests_before)
    assert load_step_list(dump_envelope(after), fit_validator=lambda _request: None) == after


def test_a_factor_resolves_by_name_to_a_parameter_path_and_refuses_the_rest() -> None:
    golden = _golden()
    address = resolve_factor(golden, "smooth_2__method__window")
    assert (address.step_index, address.path) == (2, ("method", "window"))
    refusals = {
        "smooth_2": "is not <step>__<parameter>",
        "nosuch__method": "names no step",
        "smooth_1__source": "inputs are not factors",
        "smooth_1__step": "discriminator",
        "smooth_1__method__method": "discriminator",
        "smooth_1__method__width": "has no parameter path",
    }
    for factor, reason in refusals.items():
        with pytest.raises(ValueError, match=re.escape(reason)):
            resolve_factor(golden, factor)


def _raw_signal(path: str = "raw/fe.dat", scale: float = 1.0) -> RawSignal:
    axis = np.linspace(7100.0, 7140.0, 161)
    values = 2.0 * np.exp(-0.5 * ((axis - 7120.0) / 2.5) ** 2) + 0.01 * (axis - 7100.0)
    return RawSignal(
        axis=axis.tolist(),
        values=(scale * values).tolist(),
        axis_unit="eV",
        value_unit="a.u.",
        source=SourceFile(path=path, sha256="sha256:" + "ab" * 32),
    )


def _workspace(tmp_path: Path, *raws: RawSignal) -> Workspace:
    """Open a workspace over a store and a plan store that hold the raw signals.

    Returns:
        Workspace: The workspace.
    """
    store = ObjectStore(root=tmp_path / "store")
    workspace = Workspace(store=store, plans=PlanStore(root=tmp_path / "plans"))
    for raw in raws:
        store.put(raw)
        workspace = workspace.with_document(raw)
    return workspace


def _session(tmp_path: Path, upstream: int | None = None) -> tuple[Workspace, str, Document]:
    """Run raw -> smooth(5) -> regrid -> smooth(3), after a smooth of ``upstream`` if given.

    Returns:
        tuple[Workspace, str, Document]: The workspace, the raw id and the result.
    """
    raw = _raw_signal()
    workspace = _workspace(tmp_path, raw)
    raw_id = content_hash(raw)
    source = raw_id
    if upstream is not None:
        workspace, pre = workspace.run(Smooth(source=raw_id, method=MovingAverage(window=upstream)))
        source = content_hash(document_of(pre))
    target = UniformAxis(start=7105.0, stop=7135.0, step=0.5)
    workspace, first = workspace.run(Smooth(source=source, method=MovingAverage(window=5)))
    first_id = content_hash(document_of(first))
    workspace, grid = workspace.run(Regrid(source=first_id, method="linear", target=target))
    grid_id = content_hash(document_of(grid))
    workspace, last = workspace.run(Smooth(source=grid_id, method=MovingAverage(window=3)))
    return workspace, raw_id, document_of(last)


def _list_of(
    result: Document, workspace: Workspace, names_from: ReplayStepList | None = None
) -> ReplayStepList:
    """Rebuild a result's lineage and write it as a step list over the one raw file.

    Returns:
        ReplayStepList: The list, named from ``names_from`` where given.
    """
    lineage = lineage_of(result, workspace)
    assert isinstance(lineage, Lineage)
    return step_list_of(lineage.recipe, (_raw("raw/fe.dat"),), names_from=names_from)


def _written(tmp_path: Path) -> ReplayStepList:
    """Write the step list of `_session` as the first writer does.

    Returns:
        ReplayStepList: The list with ``smooth_1``, ``regrid``, ``smooth_2``.
    """
    workspace, _, result = _session(tmp_path)
    return _list_of(result, workspace)


def test_names_cannot_be_taken_over_a_raw_entry_without_a_file_hash(tmp_path: Path) -> None:
    workspace, _, result = _session(tmp_path)
    committed = _written(tmp_path / "committed")
    lineage = lineage_of(result, workspace)
    assert isinstance(lineage, Lineage)
    unhashed = _raw("raw/fe.dat").model_copy(update={"sha256": None})
    with pytest.raises(ReplayArtefactError, match="the names cannot be taken") as caught:
        step_list_of(lineage.recipe, (unhashed,), names_from=committed)
    assert "has no sha256" in caught.value.problem
    assert "file hashes" in caught.value.next_step


def test_an_edit_on_the_list_keeps_every_factors_target(tmp_path: Path) -> None:
    """Names live on the list's entries, so a list edit cannot move one."""
    written = _written(tmp_path)
    target = resolve_factor(written, "smooth_2__method__window")
    assert target.step_index == 2
    first = written.steps[0]
    wider = first.model_copy(
        update={
            "parameters": {**first.parameters, "method": {"method": "moving_average", "window": 9}}
        }
    )
    edited = ReplayStepList(epoch=written.epoch, raw=written.raw, steps=(wider, *written.steps[1:]))
    assert effective_names(edited) == effective_names(written)
    assert resolve_factor(edited, "smooth_2__method__window") == target
    pre = _entry("smooth", _raw_node(), "pre").model_copy(update={"parameters": {"w": 7}})
    inserted = insert_step(written, 0, pre)
    moved = resolve_factor(inserted, "smooth_2__method__window")
    kept = written.steps[target.step_index].parameters
    assert inserted.steps[moved.step_index].parameters == kept
    assert moved.step_index == target.step_index + 1  # the step moved, its name with it


def _merged(tmp_path: Path) -> tuple[Workspace, Document, Document, Document]:
    """Smooth two scans and merge them in both orders.

    Returns:
        tuple[Workspace, Document, Document, Document]: The workspace, merge([A, B]),
            merge([B, A]) and merge([B, C]), where C is a third smooth of scan A.
    """
    scan_a = _raw_signal("raw/a.dat")
    scan_b = _raw_signal("raw/b.dat", scale=1.01)
    workspace = _workspace(tmp_path, scan_a, scan_b)
    made: list[str] = []
    for source, window in ((scan_a, 5), (scan_b, 5), (scan_a, 9)):
        step = Smooth(source=content_hash(source), method=MovingAverage(window=window))
        workspace, output = workspace.run(step)
        made.append(content_hash(document_of(output)))
    a, b, c = made
    results: list[Document] = []
    for sources in ((a, b), (b, a), (b, c)):
        workspace, output = workspace.run(Merge(sources=sources, weighting="equal"))
        results.append(document_of(output))
    return workspace, results[0], results[1], results[2]


def _raws_of(result: Document, workspace: Workspace) -> tuple[RawEntry, ...]:
    """Give each root of a result's lineage its raw entry, in root order.

    Returns:
        tuple[RawEntry, ...]: One entry per root, by the root's source path.
    """
    lineage = lineage_of(result, workspace)
    assert isinstance(lineage, Lineage)
    roots = (workspace.fetch(root.content_id) for root in lineage.recipe.roots)
    paths = [doc.source.path for doc in roots if isinstance(doc, RawSignal)]
    return tuple(_raw(path, sha="ab" if path.endswith("a.dat") else "cd") for path in paths)


def _merge_list(
    result: Document, workspace: Workspace, names_from: ReplayStepList | None = None
) -> ReplayStepList:
    lineage = lineage_of(result, workspace)
    assert isinstance(lineage, Lineage)
    return step_list_of(lineage.recipe, _raws_of(result, workspace), names_from=names_from)


def _name_by_digest(step_list: ReplayStepList) -> dict[str, str]:
    return dict(zip(node_digests(step_list), effective_names(step_list), strict=True))


def test_a_rebuilt_lineage_takes_its_names_from_the_committed_list_in_any_order(
    tmp_path: Path,
) -> None:
    """`merge([A, B])` and merge([B, A]) name A and B alike once a list is committed."""
    workspace, ab, ba, _ = _merged(tmp_path)
    committed = _merge_list(ab, workspace)
    assert effective_names(committed) == ("smooth_1", "smooth_2", "merge")
    reordered = _merge_list(ba, workspace, names_from=committed)
    shared = {d: n for d, n in _name_by_digest(committed).items() if n != "merge"}
    assert {d: n for d, n in _name_by_digest(reordered).items() if n != "merge"} == shared
    # planted: without the committed list the traversal order renames A and B
    plain = _merge_list(ba, workspace)
    assert {d: n for d, n in _name_by_digest(plain).items() if n != "merge"} != shared


def test_a_derived_name_skips_every_name_of_the_committed_list(tmp_path: Path) -> None:
    """A new step of a repeated kind never takes a ``kind_k`` the committed list gave another."""
    workspace, ab, _, bc = _merged(tmp_path)
    committed = _merge_list(ab, workspace)
    rebuilt = _merge_list(bc, workspace, names_from=committed)
    names = _name_by_digest(rebuilt)
    b_digest = next(d for d, n in _name_by_digest(committed).items() if n == "smooth_2")
    assert names[b_digest] == "smooth_2"
    assert sorted(names.values()) == ["merge", "smooth_2", "smooth_3"]


def test_a_rebuild_whose_upstream_changed_takes_no_name_from_the_committed_list(
    tmp_path: Path,
) -> None:
    """The stated limit: a changed upstream makes new nodes; names follow list edits only."""
    written = _written(tmp_path / "a")
    committed = rename_step(written, "smooth_1", "first")
    workspace, _, result = _session(tmp_path / "b", upstream=7)
    rebuilt = _list_of(result, workspace, names_from=committed)
    assert set(node_digests(rebuilt)).isdisjoint(node_digests(committed))
    # nothing adopted; new names skip the committed list's smooth_2, which is another node
    assert effective_names(rebuilt) == ("smooth_1", "smooth_3", "regrid", "smooth_4")
    # the open limit: a kind that occurs once keeps its kind as its name, which the
    # committed list gave another node; pinned so that a change of it shows here
    regrid = {n: d for d, n in _name_by_digest(committed).items()}["regrid"]
    assert {n: d for d, n in _name_by_digest(rebuilt).items()}["regrid"] != regrid


def test_names_survive_a_fresh_process_through_the_committed_list(tmp_path: Path) -> None:
    """A new Workspace over disk + the committed list gives the same list id."""
    workspace, _, result = _session(tmp_path)
    committed = rename_step(
        rename_step(_list_of(result, workspace), "smooth_1", "pre"), "smooth_2", "final"
    )
    entry = commit_result(result, workspace, RunLedger(path=tmp_path / "runs.jsonl"))
    assert entry.stored
    fresh = Workspace(store=workspace.store, plans=workspace.plans)
    rebuilt = _list_of(result, fresh, names_from=committed)
    assert effective_names(rebuilt) == ("pre", "regrid", "final")
    assert content_hash(rebuilt) == content_hash(committed)
    assert not (tmp_path / "plans" / "names").exists()  # no name file, ever
    assert "names" not in Workspace.model_fields
    # planted: without the committed list the fresh rebuild has other names and another id
    assert content_hash(_list_of(result, fresh)) != content_hash(committed)


def test_a_name_enters_no_node_digest_spec_key_or_document(tmp_path: Path) -> None:
    workspace, _, result = _session(tmp_path)
    lineage = lineage_of(result, workspace)
    assert isinstance(lineage, Lineage)
    plain = step_list_of(lineage.recipe, (_raw("raw/fe.dat"),))
    named = rename_step(plain, "smooth_2", "final")
    assert node_digests(named) == node_digests(plain)
    roots = lineage.recipe.roots
    assert recipe_of(named, roots).spec_key() == recipe_of(plain, roots).spec_key()
    assert recipe_of(named, roots).spec_key() == lineage.recipe.spec_key()
    assert content_hash(named) != content_hash(plain)  # inside the recipe hash
    assert set(workspace.steps) == set(_session(tmp_path / "again")[0].steps)  # plan_hash


def test_a_rename_is_a_list_edit_that_keeps_the_expected_answer() -> None:
    golden = _golden()
    renamed = rename_step(golden, "smooth_1", "first")
    assert effective_names(renamed) == ("first", "regrid_1", "smooth_2", "regrid_2", "merge")
    assert renamed.expected == golden.expected
    assert [step.name for step in renamed.steps] == [
        "first",
        "regrid_1",
        "smooth_2",
        "regrid_2",
        None,
    ]  # an old list stores the names of its repeated kinds first, so none moves
    assert load_step_list(dump_envelope(renamed), fit_validator=lambda _request: None) == renamed
    with pytest.raises(ValueError, match="names no step"):
        rename_step(golden, "smooth_9", "first")
    with pytest.raises(ValidationError, match="the same name 'regrid_1'"):
        rename_step(golden, "smooth_1", "regrid_1")
    with pytest.raises(ValidationError, match="String should match pattern"):
        rename_step(golden, "smooth_1", "Bad")
    assert effective_names(rename_step(renamed, "merge", "merge")) == effective_names(renamed)


def test_the_step_list_is_the_one_home_of_a_name() -> None:
    """No name file, no session name, no name on a lineage: `recipe.py` holds none."""
    assert not hasattr(PlanStore, "put_name")
    assert not hasattr(PlanStore, "name_of")
    assert not hasattr(Workspace, "name_of")
    source = (SRC / "project" / "recipe.py").read_text()
    assert "names/" not in source


class _Lying(Step):
    """A step whose run returns another type than its output_model; never registered."""

    unit: ClassVar[Unit] = "prepare"
    kind: ClassVar[str] = "lying"
    summary: ClassVar[str] = "Returns the wrong type."
    output_model: ClassVar[type[BaseModel]] = PrepPreview

    @override
    def run(self, fetch: FetchDocument | None = None, *, door: Door = "library") -> BaseModel:
        """Return a model that is not the output_model.

        Returns:
            BaseModel: The wrong model.
        """
        return FitEntry(input=StepNode(origin="raw", index=0), request=None)


def test_run_step_returns_the_named_output_type_and_refuses_any_other(tmp_path: Path) -> None:
    workspace, raw_id, _ = _session(tmp_path)
    step = Smooth(source=raw_id, method=MovingAverage(window=5))
    made = run_step(step, Smooth.output_model, workspace.fetch)
    assert made == step.run(workspace.fetch)
    assert type(made) is Smooth.output_model
    with pytest.raises(StepOutputError, match="outputs ReportedPreview"):
        run_step(step, PrepPreview, workspace.fetch)
    with pytest.raises(StepOutputError, match="returned FitEntry"):
        run_step(_Lying(), PrepPreview, None)


def test_every_registered_run_is_annotated_with_its_output_model() -> None:
    assert [output_annotation_problem(cls) for cls in registered_steps()] == [None] * len(
        registered_steps()
    )
    assert output_annotation_problem(_Lying) is not None


def _ellipsis_callables(source: str) -> list[int]:
    """Return the lines of every ``Callable[..., X]`` (by name or attribute) in a source.

    Returns:
        list[int]: The line numbers.
    """
    found: list[int] = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Subscript) or not isinstance(node.slice, ast.Tuple):
            continue
        target = node.value
        name = target.id if isinstance(target, ast.Name) else getattr(target, "attr", "")
        first = node.slice.elts[0] if node.slice.elts else None
        if name == "Callable" and isinstance(first, ast.Constant) and first.value is Ellipsis:
            found.append(node.lineno)
    return found


def test_the_contract_modules_hold_no_untyped_callable() -> None:
    """check_no_any does not see ``Callable[..., X]``, so this test does."""
    assert _ellipsis_callables("from typing import Callable\nf: Callable[..., int]\n") == [2]
    modules = [
        SRC / "steps" / "__init__.py",
        SRC / "project" / "step_list.py",
        SRC / "project" / "recipe.py",
        SRC / "project" / "replay_artefact.py",
        *sorted((SRC / "prep").glob("*.py")),
        *sorted((SRC / "mcp").glob("*.py")),
    ]
    assert {str(m): _ellipsis_callables(m.read_text()) for m in modules} == {
        str(m): [] for m in modules
    }


def test_a_generated_handler_is_a_view_exactly_when_its_tool_is_read_only() -> None:
    """The parameter count `_is_view` reads agrees with the tool's own flag."""
    tools = generate_tools(registered_steps(), project=None, gate=ApprovalGate())
    assert any(not tool.read_only for tool in tools)
    assert [_is_view(tool.handler) for tool in tools] == [tool.read_only for tool in tools]


def test_no_step_outside_the_prepare_unit_can_make_a_fit_input() -> None:
    """A recipe holds only steps whose output carries a document; only prepare steps do."""
    makes_document = {
        cls.kind
        for cls in registered_steps()
        if issubclass(cls.output_model, Document)
        or any(
            isinstance(info.annotation, type) and issubclass(info.annotation, Document)
            for info in cls.output_model.model_fields.values()
        )
    }
    units = {cls.kind: cls.unit for cls in registered_steps()}
    assert {units[kind] for kind in makes_document} == {"prepare"}
    assert {"seed_peaks", "apply_patch"} <= {k for k, u in units.items() if u == "fit"}
    with pytest.raises(LineageError, match="holds 0 documents"):
        document_of(FitEntry(input=StepNode(origin="raw", index=0), request=None))


END_TO_END_OPTIONS: Final = ColumnsOptions(
    table=TableFormat(delimiter=",", header_rows=1),
    value_indices=(1,),
    sigma_indices=(2,),
    axis_unit="eV",
    value_unit="counts",
)
"""How the columns ``x,y,sigma`` of the end-to-end suite's file are read."""

PREPARE_KINDS: Final = frozenset(cls.kind for cls in registered_steps() if cls.unit == "prepare")
"""The kinds of the PrepStep registry."""

GAUSSIAN: Final = FitModel(
    components=(
        GaussianPeak(
            id="g",
            amplitude=ParameterSpec(value=1.0),
            center=ParameterSpec(value=40.0),
            sigma=ParameterSpec(value=5.0),
        ),
        LinearBackground(
            id="bg", slope=ParameterSpec(value=0.0), intercept=ParameterSpec(value=0.0)
        ),
    )
)


def _kinds_outside_the_registry(recipe: Recipe) -> list[str]:
    """List the kinds of a recipe's steps that are not in the PrepStep registry.

    Args:
        recipe (Recipe): A lineage's recipe; its roots are raw signals by construction.

    Returns:
        list[str]: The kinds, in step order; empty when the lineage is prepare steps only.
    """
    return [step.kind for step in recipe.steps if step.kind not in PREPARE_KINDS]


def _list_kinds_outside_the_registry(step_list: ReplayStepList) -> list[str]:
    return [step.kind for step in step_list.steps if step.kind not in PREPARE_KINDS]


def _golden_requests(monkeypatch: pytest.MonkeyPatch) -> dict[str, list[FitRequest]]:
    """Run the fits of the golden suites and record the request of each one.

    A golden suite is one that fits against a stored golden record of fit numbers: the
    coverage-gate golden (`tests/golden/coverage_gate/theta.json`), the numerics golden
    (`tests/golden/numerics/prep.json`) and the frozen stalls of
    `tests/golden/core_stall.json`. The requests of the first two are taken where the suite
    hands them to the fit; those of the stalls are built as `tests/test_known_defects.py`
    builds them.

    The other golden records stand for no fit: `stationarity_reference.json` is checked at
    given parameter values, `uncertainty`, `project`, `project_migrated` and `schema_history`
    hold stored documents read as formats, and `report` renders a report written out by hand.

    Args:
        monkeypatch (pytest.MonkeyPatch): Puts the recorders in place.

    Returns:
        dict[str, list[FitRequest]]: The requests by suite, in the order of the fits.
    """
    seen: dict[str, list[FitRequest]] = {"coverage_gate": [], "numerics": []}
    gate_fit, numerics_fit = coverage_golden.fit_one, numerics_golden.fit_spectrum

    def record_gate(request: FitRequest) -> FitResult:
        seen["coverage_gate"].append(request)
        return gate_fit(request)

    def record_numerics(request: FitRequest) -> FitResult:
        seen["numerics"].append(request)
        return numerics_fit(request)

    monkeypatch.setattr(coverage_golden, "fit_one", record_gate)
    monkeypatch.setattr(numerics_golden, "fit_spectrum", record_numerics)
    coverage_golden.compute_fits()
    numerics_golden.compute_results()
    monkeypatch.undo()
    stalls = known_defects.Golden.model_validate_json(known_defects.GOLDEN.read_bytes())
    seen["core_stall"] = [
        FitRequest(model=case.model(), data=case.data(), settings=TrfSettings())
        for case in stalls.cases
    ]
    return seen


def _sweep_requests(folder: Path, requests: list[FitRequest]) -> int:
    """Run each request's fit through a project and sweep the lineage of its input.

    The suites build their data in code, so the data of each request is written to a text file
    and read through the read door. The stored signal is shown to be the request's input, and
    the fit runs on it with the request's model and settings.

    Args:
        folder (Path): Where the project goes; it must not exist.
        requests (list[FitRequest]): The fits of one suite.

    Returns:
        int: The fit inputs swept.
    """
    folder.mkdir()
    init_project(folder)
    session = open_project(folder, policy=PathPolicy.STRICT)
    for number, request in enumerate(requests):
        data = request.data
        columns = [data.x, data.y] + ([] if data.sigma is None else [data.sigma])
        rows = "".join(
            ",".join(repr(value) for value in row) + "\n" for row in zip(*columns, strict=True)
        )
        name = f"input-{number}.csv"
        header = "x,y,sigma" if data.sigma is not None else "x,y"
        (folder / name).write_text(f"{header}\n{rows}", encoding="ascii")
        options = ColumnsOptions(
            table=TableFormat(delimiter=",", header_rows=1),
            value_indices=(1,),
            sigma_indices=None if data.sigma is None else (2,),
            axis_unit=data.axis_unit,
            value_unit=data.value_unit,
        )
        path = ProjectPath.model_validate(name)
        (source,) = sf.read(path=path, options=options, project=session).content_ids
        stored = session.fetch(source)
        assert isinstance(stored, RawSignal)
        assert fit_data_from_signal(stored) == data
        fit = Fit(source=source, model=request.model, settings=request.settings)
        fitted, outcome = session.workspace.run(fit)
        assert isinstance(outcome, FitResult)
        on_input = lineage_of(fitted.fetch(source), fitted)
        assert isinstance(on_input, BrokenLineage)
        assert "raw signal has no steps" in on_input.reason
    return len(requests)


def _sweep_the_end_to_end_fits(folder: Path) -> int:
    """Run the fit of the synthetic end-to-end suite through a project and sweep its lineage.

    The suite of `tests/test_end_to_end_fit.py` fits the columns of its golden file directly.
    Here the same file goes through the read door, the fit input of the stored signal is shown
    to be the suite's input, and the fit runs on it. A new end-to-end fixture fails the sweep
    until it is added.

    Args:
        folder (Path): An empty folder for the project.

    Returns:
        int: The fit inputs swept.
    """
    fixtures = sorted(path.name for path in END_TO_END.parent.iterdir())
    assert fixtures == [END_TO_END.name]
    folder.mkdir()
    init_project(folder)
    (folder / END_TO_END.name).write_bytes(END_TO_END.read_bytes())
    session = open_project(folder, policy=PathPolicy.STRICT)
    signals = sf.read(
        path=ProjectPath.model_validate(END_TO_END.name),
        options=END_TO_END_OPTIONS,
        project=session,
    )
    (source,) = signals.content_ids
    _, suite_input = read_end_to_end()
    stored = session.fetch(source)
    assert isinstance(stored, RawSignal)
    assert fit_data_from_signal(stored) == suite_input
    fit = Fit(source=source, model=end_to_end_model())
    fitted, outcome = session.workspace.run(fit)
    assert isinstance(outcome, FitResult)
    on_input = lineage_of(fitted.fetch(source), fitted)
    assert isinstance(on_input, BrokenLineage)
    assert "raw signal has no steps" in on_input.reason
    on_result = lineage_of(document_of(outcome), fitted)
    assert isinstance(on_result, Lineage)
    assert _kinds_outside_the_registry(on_result.recipe) == ["fit"]  # the result, not an input
    return 1


def test_every_fit_input_lineage_holds_only_registered_steps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every fit input of the synthetic chain and the golden lists: raw nodes and prepare kinds.

    The chain of `tests/replay_chain.py` (two scans read, smoothed, regridded, merged) gives
    one fit input per step output and the raw reads; the golden lists carry no fit entry, so
    each of their step outputs stands for a fit input. A real `Fit` is run on a masked scan and
    on the input of the end-to-end suite and on the input of every fit of the golden suites
    (`_golden_requests`, which says which records are golden suites). The golden project
    documents of `tests/golden/project` are format fixtures whose parents are not stored: no
    fit of theirs runs.
    """
    assert _sweep_the_end_to_end_fits(tmp_path / "end_to_end") == 1
    requests = _golden_requests(monkeypatch)
    golden = coverage_golden.load_golden(coverage_golden.GOLDEN_PATH)
    assert golden is not None
    assert len(requests["coverage_gate"]) == len(golden.fits)
    assert len(requests["numerics"]) == 3
    assert len(requests["core_stall"]) == len(known_defects.CASES)
    for suite, made in requests.items():
        assert _sweep_requests(tmp_path / suite, made) == len(made)
    chain = build_chain(tmp_path)
    swept = 0
    assert chain.output_ids
    for content_id in chain.output_ids:
        lineage = lineage_of(chain.workspace.fetch(content_id), chain.workspace)
        assert isinstance(lineage, Lineage)
        assert _kinds_outside_the_registry(lineage.recipe) == []
        assert all(
            isinstance(chain.store.get_any(root.content_id, REGISTRY).document, RawSignal)
            for root in lineage.recipe.roots
        )
        swept += 1
    for root_id in chain.root_ids:
        raw_input = lineage_of(chain.workspace.fetch(root_id), chain.workspace)
        assert isinstance(raw_input, BrokenLineage)
        assert "raw signal has no steps" in raw_input.reason
        swept += 1
    for golden in (GOLDEN_1_0_2, GOLDEN_1_0_0):
        step_list = load_step_list(golden.read_bytes())
        assert step_list.steps
        assert _list_kinds_outside_the_registry(step_list) == []
        swept += len(step_list.steps)
    assert swept == len(chain.output_ids) + len(chain.root_ids) + 2 * len(chain.recipe.steps)
    masked = Mask(source=chain.root_ids[0], methods=(ValueRange(hi=1e9),), reason="all kept")
    workspace, made = chain.workspace.run(masked)
    assert isinstance(made, ReportedPreview)
    fit = Fit(source=made.content_id, model=GAUSSIAN)
    fitted, outcome = workspace.run(fit)
    assert isinstance(outcome, FitResult)
    on_input = lineage_of(fitted.fetch(fit.source), fitted)
    on_result = lineage_of(document_of(outcome), fitted)
    assert isinstance(on_input, Lineage)
    assert isinstance(on_result, Lineage)
    assert [step.kind for step in on_input.recipe.steps] == ["mask"]
    assert _kinds_outside_the_registry(on_input.recipe) == []
    assert _kinds_outside_the_registry(on_result.recipe) == ["fit"]  # the result, not an input


def test_a_lineage_with_a_step_outside_the_registry_is_found() -> None:
    """The planted violation: the check names a recipe step that is no prepare kind."""
    chain_step = RecipeStep(kind="fit", parameters={}, inputs=())
    smooth = RecipeStep(kind="smooth", parameters={}, inputs=())
    recipe = Recipe(
        roots=(RecipeRoot(content_id="sha256:" + "ab" * 32, result_digest="sha256:" + "cd" * 32),),
        steps=(smooth, chain_step),
    )
    assert _kinds_outside_the_registry(recipe) == ["fit"]
    listed = ReplayStepList(epoch=1, raw=(_raw("a.dat"),), steps=(_entry("fit", _raw_node()),))
    assert _list_kinds_outside_the_registry(listed) == ["fit"]


def test_a_fit_input_changed_outside_a_step_is_refused(mcp_project: ProjectSession) -> None:
    """A stored signal whose values changed on disk is refused at the fit door, nothing is fitted.

    The signal is a prepared one with its lineage; the new bytes are a canonical envelope, so
    the refusal is the content id mismatch and not a parse error. A fresh session reads the
    store; a session that still holds the document would use its own copy.
    """
    root = mcp_project.project.root
    x = np.linspace(0.0, 100.0, 80)
    scan = RawSignal(
        axis=x,
        values=5.0 * np.exp(-0.5 * ((x - 40.0) / 6.0) ** 2),
        sigma=np.full(80, 0.1),
        axis_unit="eV",
        value_unit="a.u.",
        source=SourceFile(path="raw/scan.dat", sha256="sha256:" + "22" * 32),
    )
    scan_id = mcp_project.store.put(scan)
    preview = sf.mask(
        source=scan_id, methods=(ValueRange(hi=1e9),), reason="all kept", project=mcp_project
    )
    prepared_id = mcp_project.store.put(preview.signal)
    assert prepared_id == preview.content_id
    sf.fit(source=prepared_id, model=GAUSSIAN, project=mcp_project)
    sf.fit(source=prepared_id, model=GAUSSIAN, project=open_project(root, policy=PathPolicy.STRICT))
    fits_before = [entry.kind for entry in mcp_project.operations.entries()]
    assert fits_before.count("fit") == 2

    path = mcp_project.store.object_path(prepared_id)
    envelope = json.loads(path.read_bytes())
    envelope["body"]["values"][3] += 1.0
    changed = canonical_json(envelope)
    assert changed != path.read_bytes()
    path.write_bytes(changed)

    fresh = open_project(root, policy=PathPolicy.STRICT)
    with pytest.raises(StoreError, match="damaged: its stored bytes hash to"):
        sf.fit(source=prepared_id, model=GAUSSIAN, project=fresh)
    with pytest.raises(StoreError, match="damaged"):
        fresh.fetch(prepared_id)
    assert [entry.kind for entry in fresh.operations.entries()] == fits_before


def test_the_door_parity_set_is_the_registered_prepare_kinds_not_the_union() -> None:
    members = typing.get_args(typing.get_args(PrepStepSpec.__value__)[0])
    union = {member.model_fields["step"].default for member in members}
    registered = {cls.kind for cls in registered_steps() if cls.unit == "prepare"}
    slots = {"chirp_correct", "subtract_background"}  # contract slots, not registered
    assert union - registered == slots
    assert registered <= union


def test_the_step_list_json_names_no_step_name_key_for_an_unnamed_unique_kind() -> None:
    step_list = ReplayStepList(
        epoch=1, raw=(_raw("a.dat"),), steps=(_entry("smooth", _raw_node()),)
    )
    body = json.loads(dump_envelope(step_list))["body"]
    assert "name" not in body["steps"][0]
