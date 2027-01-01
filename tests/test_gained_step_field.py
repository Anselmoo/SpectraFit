"""A kept step still runs after its kind gained an optional field.

The projects are made with the steps of today and read with a later `Smooth` (`tests.later_smooth`).
A step runs again if it holds the recorded values and, for a field the record does not know, its
default; then it has the same digest and makes the same documents. A step that reads a recorded
value as another one, or whose new field says that its absence means something else than its
default, is refused with `LineageError`.
"""

import subprocess
import sys
from pathlib import Path
from typing import ClassVar, Final, Self, TypedDict, Unpack

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import BaseModel, Field, JsonValue, TypeAdapter, model_validator
from pydantic.config import JsonDict
from tests import later_smooth
from tests.later_smooth import (
    DoublingSmooth,
    Edge,
    LaterAverage,
    LaterSmooth,
    PlainAverage,
    PlainSmooth,
    install,
)

from spectrafit.fitting import LmSettings
from spectrafit.fitting.fit_step import Fit
from spectrafit.model.components import FitModel, GaussianPeak, ParameterSpec
from spectrafit.prep.smooth import MovingAverage, Smooth
from spectrafit.project.agent_actions import ProposeAction, StoredProposal
from spectrafit.project.commit import commit_result
from spectrafit.project.commit_step import rebuilt_step
from spectrafit.project.hashing import NUMERICS_EPOCH, content_hash, plan_hash, recorded_plan_hash
from spectrafit.project.ledger import RunEntry, RunLedger
from spectrafit.project.operation_log import operation_of
from spectrafit.project.operations import proposed_step
from spectrafit.project.paths import StoredStep
from spectrafit.project.recipe import (
    Lineage,
    LineageError,
    PlanStore,
    SkippedLine,
    Workspace,
    document_of,
    lineage_of,
)
from spectrafit.project.registry import REGISTRY, STATE_REGISTRY
from spectrafit.project.store import ObjectStore
from spectrafit.project.tiers import RawSignal, SourceFile
from spectrafit.schema import canonical_json
from spectrafit.steps import ABSENT_MEANS, Step

_PARAMETERS: Final = TypeAdapter(dict[str, JsonValue])
_ID: Final = "sha256:" + "11" * 32
_EDGES: Final = st.sampled_from([None, "keep", "drop"])
_STEP: Final = Smooth(source=_ID, method=MovingAverage(window=5))


class _RunOptions(TypedDict):
    """The options `replay_fresh` passes to `subprocess.run`."""

    input: bytes
    capture_output: bool
    timeout: float
    check: bool


_KEEP: Final[JsonDict] = {ABSENT_MEANS: "keep"}


class _Declared(Smooth):
    """The step with a new plain field that says what its absence means.

    Attributes:
        edge (Edge): The field.
    """

    edge: Edge = Field(default="keep", json_schema_extra=_KEEP)


class _DeclaredOther(Smooth):
    """The same step after its new field got another default.

    Attributes:
        edge (Edge): The field.
    """

    edge: Edge = Field(default="drop", json_schema_extra=_KEEP)


class _DeclaredOtherAverage(PlainAverage):
    """The method after its new plain field got another default.

    Attributes:
        edge (Edge): The field.
    """

    edge: Edge = Field(default="drop", json_schema_extra=_KEEP)


class _DeclaredOtherNested(PlainSmooth):
    """The step whose method has another default.

    Attributes:
        method (_DeclaredOtherAverage): The method.
    """

    method: _DeclaredOtherAverage


class _Derives(PlainSmooth):
    """The step whose validator gives the new field a value of its own."""

    @model_validator(mode="after")
    def _drops(self) -> Self:
        """Set the field without marking it as given.

        Returns:
            Self: The step.
        """
        vars(self)["edge"] = "drop"
        return self


class _OtherDefault(LaterSmooth):
    """The later step after its new field got another default.

    Attributes:
        edge (Edge): The field.
    """

    edge: Edge = Field(default="drop", exclude_if=later_smooth.keeps)


class _OtherAverage(LaterAverage):
    """The later method after its new field got another default.

    Attributes:
        edge (Edge): The field.
    """

    edge: Edge = Field(default="drop", exclude_if=later_smooth.keeps)


class _OtherNestedDefault(LaterSmooth):
    """The later step whose method has another default.

    Attributes:
        method (_OtherAverage): The method.
    """

    method: _OtherAverage


class _Rereads(Smooth):
    """The step with a validator that reads a recorded value as another one."""

    @model_validator(mode="after")
    def _masks(self) -> Self:
        """Read the recorded ``copy_unsmoothed`` as ``mask``.

        Returns:
            Self: The step.
        """
        if self.short_run == "mask":
            return self
        return self.model_copy(update={"short_run": "mask"})


class _RecordedDefault(Smooth):
    """The step with another default of a field that every record holds.

    Attributes:
        mask_policy (Literal['raise', 'per_segment']): The field.
    """

    mask_policy: later_smooth.MaskPolicy = "per_segment"


def _raw() -> RawSignal:
    axis = np.linspace(7100.0, 7140.0, 81)
    values = 2.0 * np.exp(-0.5 * ((axis - 7120.0) / 2.5) ** 2) + 0.01 * (axis - 7100.0)
    source = SourceFile(path="raw/fe_k.dat", sha256="sha256:" + "ab" * 32)
    return RawSignal(
        axis=axis.tolist(),
        values=values.tolist(),
        axis_unit="eV",
        value_unit="a.u.",
        source=source,
    )


class _Project(BaseModel):
    """A project with one committed result of the step of today.

    Attributes:
        store (ObjectStore): Its objects.
        ledger (RunLedger): Its runs.
        first (RunEntry): The commit.
        digest (str): The operation digest of the step.
    """

    store: ObjectStore
    ledger: RunLedger
    first: RunEntry
    digest: str

    def workspace(self) -> Workspace:
        """Open the project as a later process does: it knows only the disk.

        Returns:
            Workspace: A workspace that holds nothing yet.
        """
        return Workspace(store=self.store, plans=PlanStore(root=self.store.root))

    def commit_again(self) -> RunEntry:
        """Commit the stored result once more, with a replay in a fresh process.

        Returns:
            RunEntry: What the commit says.
        """
        assert self.first.content_id is not None
        document = self.store.fetch(self.first.content_id, REGISTRY)
        return commit_result(document, self.workspace(), self.ledger)


def _committed(root: Path) -> _Project:
    store, ledger = ObjectStore(root=root / "s"), RunLedger(path=root / "runs.jsonl")
    raw = _raw()
    store.put(raw)
    step = Smooth(source=content_hash(raw), method=MovingAverage(window=5))
    workspace = Workspace(store=store, plans=PlanStore(root=store.root)).with_document(raw)
    workspace, output = workspace.run(step)
    first = commit_result(document_of(output), workspace, ledger)
    assert first.stored
    return _Project(store=store, ledger=ledger, first=first, digest=plan_hash(step))


def _replays_as(patch: pytest.MonkeyPatch, later: type[Smooth]) -> list[list[str]]:
    """Make this process and the replay process a later version.

    Args:
        patch (pytest.MonkeyPatch): Takes it back.
        later (type[Smooth]): One of `later_smooth.LATER`.

    Returns:
        list[list[str]]: The commands of the replays started so far.
    """
    install(patch, later)
    real_run = subprocess.run
    started: list[list[str]] = []

    def run_later(
        argv: list[str], **options: Unpack[_RunOptions]
    ) -> subprocess.CompletedProcess[bytes]:
        started.append(argv)
        script = [sys.executable, "-I", str(later_smooth.SCRIPT), later.__name__]
        return real_run(script, **options)

    patch.setattr(subprocess, "run", run_later)
    return started


@pytest.mark.parametrize("later", [LaterSmooth, PlainSmooth])
def test_a_result_of_a_step_that_gained_fields_replays_to_the_same_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, later: type[Smooth]
) -> None:
    """The project is committed today; the later version knows it from the disk only."""
    project = _committed(tmp_path)
    kept_object = project.store.object_path(project.digest)
    before = kept_object.read_bytes()
    started = _replays_as(monkeypatch, later)
    again = project.commit_again()
    assert len(started) == 1
    assert again.stored, again.reason
    first = project.first
    assert (again.content_id, again.spec_key, again.result_digest) == (
        first.content_id,
        first.spec_key,
        first.result_digest,
    )
    kept = project.workspace().step(project.digest)
    assert isinstance(kept, later)
    workspace, output = project.workspace().run(kept)
    assert content_hash(document_of(output)) == first.content_id
    assert list(workspace.steps) == [project.digest]
    assert PlanStore(root=project.store.root).put(kept) == project.digest
    assert kept_object.read_bytes() == before


def test_a_default_that_changes_the_numbers_is_not_stored_as_the_old_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The field does not say what its absence means, so only the replay can tell."""
    project = _committed(tmp_path)
    started = _replays_as(monkeypatch, DoublingSmooth)
    again = project.commit_again()
    assert len(started) == 1
    assert not again.stored


def test_a_step_read_from_a_record_and_changed_is_a_new_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only the step as recorded keeps the recorded parameters."""
    plans = PlanStore(root=tmp_path)
    digest = plans.put(_STEP)
    install(monkeypatch, PlainSmooth)
    kept = plans.get(digest)
    assert isinstance(kept, PlainSmooth)
    changes: list[dict[str, str]] = [{"edge": "drop"}, {"edge": "keep"}, {"short_run": "mask"}]
    for change in changes:
        new = kept.model_copy(update=change)
        fresh = PlainSmooth.model_validate(new.model_dump(mode="json"))
        assert plan_hash(new) == plan_hash(fresh) != digest
        assert plans.get(plans.put(new)) == fresh
    assert plan_hash(kept) == digest


def test_a_kept_proposal_of_a_step_that_gained_a_field_can_still_be_accepted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked = ProposeAction(
        action="smooth",
        parameters_json=canonical_json(_STEP.model_dump(mode="json")).decode(),
        rationale="less noise",
        predicted_outcome="a smoother line",
    )
    stored = StoredProposal(proposal_id=1, proposal=asked.stored_form(), state="open")
    install(monkeypatch, PlainSmooth)
    step = proposed_step(stored)
    assert isinstance(step, PlainSmooth)
    assert plan_hash(step) == plan_hash(_STEP) == stored.proposal.input_digest


@pytest.mark.parametrize("later", [LaterSmooth, PlainSmooth, _Declared, _RecordedDefault])
def test_a_kept_step_reads_as_itself(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, later: type[Smooth]
) -> None:
    """With new fields of each form, and with another default of a field the record holds."""
    plans = PlanStore(root=tmp_path)
    digest = plans.put(_STEP)
    line = operation_of(_STEP, operation_id=1, origin="human", run_id=None)
    install(monkeypatch, later)
    for step in (plans.get(digest), rebuilt_step(line)):
        assert isinstance(step, later)
        assert plan_hash(step) == digest
        assert step.mask_policy == "raise"


@pytest.mark.parametrize(
    "later",
    [
        _DeclaredOther,
        _DeclaredOtherNested,
        _Derives,
        _OtherDefault,
        _OtherNestedDefault,
        _Rereads,
    ],
    ids=lambda c: c.__name__,
)
def test_a_kept_step_that_would_say_something_else_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, later: type[Smooth]
) -> None:
    plans = PlanStore(root=tmp_path)
    digest = plans.put(_STEP)
    line = operation_of(_STEP, operation_id=1, origin="human", run_id=None)
    install(monkeypatch, later)
    with pytest.raises(LineageError, match="reads as another step in this version"):
        plans.get(digest)
    skipped = rebuilt_step(line)
    assert isinstance(skipped, SkippedLine)
    assert skipped.reason == "plan_hash_differs"


def test_a_kept_step_with_a_field_that_is_gone_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A step that uses the new option, read by the version before it."""
    plans = PlanStore(root=tmp_path)
    used = LaterSmooth(source=_ID, method=LaterAverage(window=5), edge="drop")
    silent = LaterSmooth(source=_ID, method=LaterAverage(window=5))
    install(monkeypatch, LaterSmooth)
    digests = [plans.put(step) for step in (used, silent)]
    assert plans.get(digests[0]) == used
    install(monkeypatch, Smooth)
    with pytest.raises(LineageError, match="is not a valid step"):
        plans.get(digests[0])
    assert plans.get(digests[1]) == _STEP, "a step that does not use it still reads"


def _old_fit() -> dict[str, JsonValue]:
    one = ParameterSpec(value=1.0)
    peak = GaussianPeak(id="p1", center=one, amplitude=one, sigma=one)
    step = Fit(source=_ID, model=FitModel(components=(peak,)))
    old: JsonValue = {"solver": "lm", "max_iterations": 50, "tolerance": 1e-8}
    return _PARAMETERS.validate_python({**step.model_dump(mode="json"), "settings": old})


def test_a_step_under_the_old_option_names_is_compared_too(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its digest is over the old names, so it cannot tell; the recorded parameters can."""

    class _LaterFit(Fit):
        edge: Edge = "keep"

    class _OtherFit(Fit):
        edge: Edge = Field(default="drop", json_schema_extra=_KEEP)

    plans = PlanStore(root=tmp_path)
    kept = StoredStep(epoch=NUMERICS_EPOCH, kind="fit", parameters=_old_fit())
    digest = plans.store.put(kept, STATE_REGISTRY)
    step = plans.get(digest)
    assert isinstance(step, Fit)
    assert isinstance(step.settings, LmSettings)
    assert step.settings.iteration_limit == 50
    install(monkeypatch, _LaterFit)
    later = plans.get(digest)
    assert isinstance(later, _LaterFit)
    assert later.settings == step.settings
    install(monkeypatch, _OtherFit)
    with pytest.raises(LineageError, match="reads as another step in this version"):
        plans.get(digest)


@given(
    window=st.integers(1, 20).map(lambda half: 2 * half + 1),
    edges=st.tuples(st.sampled_from(["keep", "drop"]), st.sampled_from(["keep", "drop"])),
)
def test_the_digest_of_today_stays_exactly_while_no_new_field_is_used(
    window: int, edges: tuple[Edge, Edge]
) -> None:
    today = Smooth(source=_ID, method=MovingAverage(window=window))
    method = LaterAverage(window=window, edge=edges[0])
    later = LaterSmooth(source=_ID, method=method, edge=edges[1])
    assert (plan_hash(later) == plan_hash(today)) == (edges == ("keep", "keep"))
    assert LaterSmooth.model_validate(later.model_dump(mode="json")) == later


@given(window=st.integers(1, 20).map(lambda half: 2 * half + 1), edge=_EDGES, inner=_EDGES)
def test_a_step_is_tied_to_its_record_only_if_the_record_says_what_it_holds(
    window: int, edge: Edge | None, inner: Edge | None
) -> None:
    """Each new plain field is in the record or not, in the step and in its method."""
    record = Smooth(source=_ID, method=MovingAverage(window=window)).model_dump(mode="json")
    if edge is not None:
        record["edge"] = edge
    if inner is not None:
        record["method"]["edge"] = inner
    step = PlainSmooth.model_validate(record).as_recorded(record)
    assert step is not None
    assert (step.edge, step.method.edge) == (edge or "keep", inner or "keep")
    assert step.recorded_parameters() == record
    assert plan_hash(step) == recorded_plan_hash("smooth", canonical_json(record).decode())
    other = {**record, "method": {**record["method"], "window": window + 2}}
    assert PlainSmooth.model_validate(record).as_recorded(other) is None


class _Part(BaseModel):
    """A part that gained a field.

    Attributes:
        size (int): The recorded value.
        tags (list[str]): A field whose default a factory makes.
    """

    size: int
    tags: list[str] = Field(default_factory=list)


class _OtherPart(_Part):
    """The part after its new field got another default.

    Attributes:
        edge (Edge): The field.
    """

    edge: Edge = Field(default="drop", json_schema_extra=_KEEP)


class _Parts[P: _Part](Step):
    """A step that holds its parts in a tuple and in a mapping.

    Attributes:
        row (tuple[P, ...]): Parts.
        named (dict[str, P]): Parts.
    """

    kind: ClassVar[str] = "toy_parts"

    row: tuple[P, ...] = ()
    named: dict[str, P]


@pytest.mark.parametrize(
    ("record", "same"),
    [
        ({"row": [{"size": 1}], "named": {"a": {"size": 2}}}, True),
        ({"row": [{"size": 1.0}], "named": {}}, True),
        ({"row": [{"size": True}], "named": {}}, False),
        ({"row": [], "named": {}}, True),
    ],
)
def test_the_parts_of_a_step_are_compared_as_json_at_any_depth(
    record: dict[str, JsonValue], *, same: bool
) -> None:
    step = _Parts[_Part].model_validate(record).as_recorded(record)
    assert (step is not None) == same
    if step is not None:
        assert step.recorded_parameters() == record


@pytest.mark.parametrize(
    "record",
    [{"row": [{"size": 1}], "named": {}}, {"row": [], "named": {"a": {"size": 1}}}],
)
def test_another_default_is_found_in_a_tuple_and_in_a_mapping(record: dict[str, JsonValue]) -> None:
    assert _Parts[_OtherPart].model_validate(record).as_recorded(record) is None


def test_the_lineage_of_a_step_with_silent_fields_keeps_its_spec(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = _raw()
    step = Smooth(source=content_hash(raw), method=MovingAverage(window=5))
    workspace, output = Workspace().with_document(raw).run(step)
    before = lineage_of(document_of(output), workspace)
    install(monkeypatch, LaterSmooth)
    same = LaterSmooth(source=content_hash(raw), method=LaterAverage(window=5))
    workspace, output = Workspace().with_document(raw).run(same)
    after = lineage_of(document_of(output), workspace)
    assert isinstance(before, Lineage)
    assert after == before
