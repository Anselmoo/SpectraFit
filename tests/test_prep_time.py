"""ShiftT0 works end to end; ChirpCorrect is a contract slot, a step kind that refuses to run."""

import pickle
from pathlib import Path
from typing import get_args

import numpy as np
import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError
from hypothesis import given
from hypothesis import strategies as st
from pydantic import BaseModel, ValidationError
from tests.agent_proposals import committed, file_proposal, file_tool_proposal
from tests.public_snapshot import pinned_step_kinds

from spectrafit.errors import NotYetAvailableError
from spectrafit.mcp import build_server
from spectrafit.prep.base import NoDocumentSourceError, PrepInputError, PrepPreview
from spectrafit.prep.time import (
    ChirpCorrect,
    ChirpModel,
    ShiftT0,
    check_chirp_input,
    chirp_correct,
    shift_t0,
)
from spectrafit.prep.union import PREP_STEP, PrepStepSpec, load_step_toml
from spectrafit.project import RawSignal, SourceFile, content_hash
from spectrafit.project.annotations import Annotation
from spectrafit.project.approval import ApprovalGate, approval_from_token
from spectrafit.project.hashing import plan_hash
from spectrafit.project.operations import commit_step
from spectrafit.project.session import ProjectSession
from spectrafit.project.source import store_fetcher
from spectrafit.project.store import ObjectStore
from spectrafit.steps import FetchDocument, Step, registered_steps

pytestmark = [pytest.mark.anyio]

SOURCE = SourceFile(path="raw/ta.dat", sha256="sha256:" + "22" * 32)
CHIRP = ChirpModel(reference_nm=500.0, coefficients_ps=(0.1, 2e-3, -1e-5))
OTHER_ID = "sha256:" + "cd" * 32


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def _kinetic(axis_unit: str = "ps") -> RawSignal:
    return RawSignal(
        axis=[-1.0, 0.0, 0.5, 2.0],
        values=[0.0, 0.1, 0.8, 0.4],
        axis_unit=axis_unit,
        value_unit="mOD",
        source=SOURCE,
    )


def _source_of(signal: RawSignal | Annotation, as_id: str | None = None) -> FetchDocument:
    # A FetchDocument over a dict, for steps run without a store on disk.
    table: dict[str, BaseModel] = {as_id or content_hash(signal): signal}
    return table.__getitem__


# --- the union --------------------------------------------------------------------------


#: The contract slots: members of the union that are not registered.
SLOTS = {"chirp_correct", "subtract_background"}
#: The kinds of 2.0; none of them may leave the union.
KINDS_2_0 = {
    "shift_t0",
    "chirp_correct",
    "mask",
    "smooth",
    "regrid",
    "merge",
    "combine",
    "derivative",
    "despike",
    "subtract_background",
    "calibrate_velocity",
}
#: The kinds of the generated union; one beyond 2.0 must stand in the hand-edited API snapshot.
UNION_KINDS = {member.kind for member in get_args(get_args(PrepStepSpec.__value__)[0])}


def test_the_closed_union_holds_exactly_the_pinned_kinds() -> None:
    members = get_args(get_args(PrepStepSpec.__value__)[0])
    assert len(members) == len(UNION_KINDS)
    assert UNION_KINDS >= KINDS_2_0
    assert set(pinned_step_kinds()) >= UNION_KINDS - KINDS_2_0
    assert all(issubclass(member, Step) for member in members)
    assert all(member.unit == "prepare" for member in members)
    for member in members:
        assert {"content_id", "signal"} <= set(member.output_model.model_fields)
        assert ("source" in member.model_fields) != ("sources" in member.model_fields)


def test_the_discriminator_equals_the_kind() -> None:
    signal_id = content_hash(_kinetic())
    for step in (
        ShiftT0(source=signal_id, shift_ps=0.5),
        ChirpCorrect(source=signal_id, model=CHIRP),
    ):
        assert step.step == step.kind


def test_option_models_are_frozen() -> None:
    step = ShiftT0(source=content_hash(_kinetic()), shift_ps=0.5)
    with pytest.raises(ValidationError):
        step.shift_ps = 1.0  # ty: ignore[invalid-assignment]
    assert ChirpCorrect.model_config.get("frozen") is True
    with pytest.raises(ValidationError):
        CHIRP.reference_nm = 1.0  # ty: ignore[invalid-assignment]


@pytest.mark.parametrize(
    "step",
    [
        ShiftT0(source="sha256:" + "ab" * 32, shift_ps=0.125),
        ChirpCorrect(source="sha256:" + "ab" * 32, model=CHIRP, resample="none"),
    ],
    ids=lambda step: step.kind,
)
def test_json_round_trip_keeps_the_step_and_its_hash(step: PrepStepSpec) -> None:
    again = PREP_STEP.validate_json(step.model_dump_json())
    assert again == step
    assert plan_hash(again) == plan_hash(step)


def test_shift_t0_reads_from_toml() -> None:
    text = f'step = "shift_t0"\nsource = "{OTHER_ID}"\nshift_ps = 0.12\n'
    step = load_step_toml(text)
    assert step == ShiftT0(source=OTHER_ID, shift_ps=0.12)
    assert plan_hash(step) == plan_hash(ShiftT0(source=OTHER_ID, shift_ps=0.12))


def test_chirp_correct_reads_from_toml() -> None:
    text = (
        f'step = "chirp_correct"\nsource = "{OTHER_ID}"\n'
        "[model]\nreference_nm = 500.0\ncoefficients_ps = [0.1, 2e-3, -1e-5]\n"
    )
    step = load_step_toml(text)
    assert step == ChirpCorrect(source=OTHER_ID, model=CHIRP)
    assert plan_hash(step) == plan_hash(ChirpCorrect(source=OTHER_ID, model=CHIRP))


def test_an_unknown_step_kind_is_refused() -> None:
    with pytest.raises(ValidationError, match="does not match any of the expected tags"):
        load_step_toml(f'step = "deglitch"\nsource = "{OTHER_ID}"\n')


def test_a_bin_step_is_refused_from_toml() -> None:
    """The closed union has no ``bin`` kind: a TOML step naming it fails validation."""
    assert "bin" not in UNION_KINDS
    with pytest.raises(ValidationError, match="does not match any of the expected tags"):
        load_step_toml(f'step = "bin"\nsource = "{OTHER_ID}"\n')


@pytest.mark.parametrize(
    "coefficients",
    [(), (1.0,) * 7, (float("nan"),), (float("inf"), 0.0)],
    ids=["none", "seven", "nan", "inf"],
)
def test_chirp_model_bounds_its_coefficients(coefficients: tuple[float, ...]) -> None:
    with pytest.raises(ValidationError):
        ChirpModel(reference_nm=500.0, coefficients_ps=coefficients)


@pytest.mark.parametrize("reference", [0.0, -1.0, float("inf"), float("nan")])
def test_chirp_reference_must_be_positive_and_finite(reference: float) -> None:
    with pytest.raises(ValidationError):
        ChirpModel(reference_nm=reference, coefficients_ps=(0.0,))


@pytest.mark.parametrize("shift", [float("nan"), float("inf"), float("-inf")])
def test_shift_must_be_finite(shift: float) -> None:
    with pytest.raises(ValidationError):
        ShiftT0(source=OTHER_ID, shift_ps=shift)


# --- ShiftT0 ----------------------------------------------------------------------------


@given(shift=st.floats(-100.0, 100.0, allow_nan=False))
def test_shift_t0_moves_the_axis_only(shift: float) -> None:
    signal = _kinetic()
    out = shift_t0(ShiftT0(source=content_hash(signal), shift_ps=shift), signal)
    assert np.array_equal(out.values, signal.values)
    assert np.array_equal(out.axis, signal.axis + shift)
    assert (out.axis_unit, out.value_unit) == (signal.axis_unit, signal.value_unit)


def test_shift_t0_records_its_lineage() -> None:
    signal = _kinetic()
    step = ShiftT0(source=content_hash(signal), shift_ps=0.25)
    out = shift_t0(step, signal)
    assert out.parents == (content_hash(signal),)
    assert out.operation.name == "shift_t0"
    assert out.operation.digest == plan_hash(step)


def test_shift_t0_refuses_a_signal_its_source_does_not_name() -> None:
    signal = _kinetic()
    with pytest.raises(PrepInputError) as error:
        shift_t0(ShiftT0(source=OTHER_ID, shift_ps=0.25), signal)
    assert str(error.value) == (
        f"shift_t0 was given {content_hash(signal)}, but its source is {OTHER_ID}. "
        "Next step: apply the step to the signal its source names."
    )


def test_shift_t0_refuses_an_axis_that_is_not_time_in_ps() -> None:
    signal = _kinetic(axis_unit="eV")
    with pytest.raises(PrepInputError, match=r"this axis is in 'eV'"):
        shift_t0(ShiftT0(source=content_hash(signal), shift_ps=0.25), signal)


def test_run_previews_the_prepared_signal_and_its_id() -> None:
    signal = _kinetic()
    step = ShiftT0(source=content_hash(signal), shift_ps=1.5)
    preview = step.run(_source_of(signal))
    assert isinstance(preview, PrepPreview)
    assert preview.signal == shift_t0(step, signal)
    assert preview.content_id == content_hash(preview.signal)


def test_run_without_a_project_says_so() -> None:
    step = ShiftT0(source=OTHER_ID, shift_ps=1.5)
    with pytest.raises(NoDocumentSourceError, match="no project is open"):
        step.run()


def test_run_refuses_a_document_that_is_not_a_signal() -> None:
    note = Annotation.model_validate(
        {"target": OTHER_ID, "author": "a", "created": "2026-11-14T00:00:00Z", "text": "t"}
    )
    step = ShiftT0(source=OTHER_ID, shift_ps=1.5)
    with pytest.raises(PrepInputError) as error:
        step.run(_source_of(note, as_id=OTHER_ID))
    assert str(error.value) == (
        f"{OTHER_ID} is not a signal, so shift_t0 cannot prepare it. "
        "Next step: pass the content id of a raw or prepared signal."
    )


def test_run_reads_through_the_object_store(tmp_path: Path) -> None:
    store = ObjectStore(root=tmp_path)
    signal_id = store.put(_kinetic())
    preview = ShiftT0(source=signal_id, shift_ps=2.0).run(store_fetcher(store))
    assert np.array_equal(preview.signal.axis, _kinetic().axis + 2.0)


def test_the_plan_hash_does_not_depend_on_the_store(tmp_path: Path) -> None:
    step = ShiftT0(source=content_hash(_kinetic()), shift_ps=2.0)
    before = plan_hash(step)
    for name in ("a", "b"):
        store = ObjectStore(root=tmp_path / name)
        store.put(_kinetic())
        step.run(store_fetcher(store))
    assert plan_hash(step) == before


def test_commit_runs_the_step_against_the_source_and_logs_one_operation(
    mcp_project: ProjectSession,
) -> None:
    signal = _kinetic()
    step = ShiftT0(source=mcp_project.store.put(signal), shift_ps=1.0)
    gate = ApprovalGate(agent_commits=True)
    file_proposal(mcp_project, step)
    dry = commit_step(
        step, approval=approval_from_token(None), project=mcp_project, gate=gate, door="mcp"
    )
    assert dry.confirm_token is not None
    done = commit_step(
        step,
        approval=approval_from_token(dry.confirm_token),
        project=mcp_project,
        gate=gate,
        door="mcp",
    )
    assert done.status == "committed"
    assert [entry.kind for entry in committed(mcp_project)] == ["shift_t0"]


# --- ChirpCorrect -----------------------------------------------------------------------


def test_chirp_correct_is_refused_on_a_1d_signal_before_it_runs() -> None:
    signal = _kinetic()
    step = ChirpCorrect(source=content_hash(signal), model=CHIRP)
    with pytest.raises(PrepInputError) as error:
        check_chirp_input(step, signal)
    assert str(error.value) == (
        "chirp_correct needs a 2-D map with dimensions 'time' and 'wavelength'; this signal "
        "is 1-D. Next step: apply it to a 2-D transient-absorption map."
    )
    with pytest.raises(PrepInputError, match="this signal is 1-D"):
        step.run(_source_of(signal))


def test_chirp_correct_is_not_yet_available() -> None:
    signal = _kinetic()
    with pytest.raises(NotYetAvailableError, match="chirp_correct") as caught:
        chirp_correct(ChirpCorrect(source=content_hash(signal), model=CHIRP), signal)
    assert (caught.value.feature, caught.value.issue) == (
        "chirp_correct",
        "chirp correction of time-resolved maps",
    )
    assert caught.value.planned == "a later release"
    assert str(caught.value).startswith(
        "chirp_correct is not available in this version. Next step: "
    )


def test_not_yet_available_pickles_with_its_fields() -> None:
    error = NotYetAvailableError("chirp_correct", "a later release", "chirp correction")
    copy = pickle.loads(pickle.dumps(error))  # noqa: S301  # our own bytes
    assert vars(copy) == vars(error)
    assert str(copy) == str(error)


# --- doors ------------------------------------------------------------------------------


def test_only_implemented_prep_steps_are_registered() -> None:
    prep = {step.kind for step in registered_steps() if step.unit == "prepare"}
    assert prep == UNION_KINDS - SLOTS


async def test_mcp_lists_shift_t0_and_not_chirp_correct(mcp_project: ProjectSession) -> None:
    server = build_server(project=mcp_project)
    async with Client(server) as client:
        names = {tool.name for tool in await client.list_tools()}
    assert {"prep_shift_t0", "prep_shift_t0_commit"} <= names
    assert not any(name.startswith("prep_chirp_correct") for name in names)


async def test_mcp_shift_t0_previews_and_commits(mcp_project: ProjectSession) -> None:
    store = mcp_project.store
    signal_id = store.put(_kinetic())
    server = build_server(project=mcp_project, gate=ApprovalGate(agent_commits=True))
    step = {"source": signal_id, "shift_ps": 0.5}
    file_tool_proposal(mcp_project, "prep_shift_t0", step)
    async with Client(server) as client:
        view = await client.call_tool("prep_shift_t0", {"step": step})
        dry = await client.call_tool("prep_shift_t0_commit", {"step": step})
        assert dry.structured_content is not None
        token = dry.structured_content["confirm_token"]
        await client.call_tool("prep_shift_t0_commit", {"step": step, "confirm_token": token})
    assert view.structured_content is not None
    assert view.structured_content["signal"]["axis"] == [-0.5, 0.5, 1.0, 2.5]
    assert view.structured_content["signal"]["parents"] == [signal_id]
    assert [entry.kind for entry in committed(mcp_project)] == ["shift_t0"]


async def test_mcp_shift_t0_without_a_project_returns_the_english_error() -> None:
    async with Client(build_server()) as client:
        with pytest.raises(ToolError, match=r"no project is open\. Next step: open the project"):
            await client.call_tool("prep_shift_t0", {"step": {"source": OTHER_ID, "shift_ps": 1.0}})
