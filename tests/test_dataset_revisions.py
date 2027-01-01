"""The revisions of a dataset: listing, change and reading at every door.

The oracles are not the code under test: the expected listings are written by hand from the
steps a test runs, a naive model holds the parents of each signal a random session made, and the
content id is recomputed from the raw bytes with `hashlib` and the documented preimage.
"""

import hashlib
import json
import re
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Final, override

import numpy as np
import pytest
from fastmcp import Client
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, initialize, invariant, precondition, rule
from pydantic import JsonValue
from tests.agent_proposals import file_proposal
from tests.prep_signals import raw
from tests.test_prep_preview_doors import _cli, _mcp
from tests.test_recipe_doors import CASES, NOTEBOOK, REGISTERED, SIGNALS, Ids, _fresh_project

import spectrafit as sf
from spectrafit.cli import _exit_codes as codes
from spectrafit.cli import app, run_cli
from spectrafit.errors import LogError
from spectrafit.mcp import build_server
from spectrafit.model.components import FitModel, LinearBackground, ParameterSpec
from spectrafit.prep.mask import ValueRange
from spectrafit.prep.smooth import GaussianKernel, MovingAverage, Smooth
from spectrafit.project.annotations import Annotation as Note
from spectrafit.project.annotations import AnnotationLog, DecideQc, qc_state
from spectrafit.project.approval import ApprovalGate
from spectrafit.project.dataset_revisions import (
    DatasetRev,
    DatasetRevisions,
    ListDatasetRevisions,
    dataset_revisions,
    read_revision,
)
from spectrafit.project.operation_log import Operation
from spectrafit.project.operations import run_view_step
from spectrafit.project.recipe import LineageError
from spectrafit.project.session import (
    PROJECT_ENV,
    ProjectBindingError,
    ProjectSession,
    init_project,
    open_project,
)
from spectrafit.project.store import ObjectStore, StoreError
from spectrafit.project.tiers import PreparedSignal
from spectrafit.schema import dump_envelope
from spectrafit.steps import run_step
from spectrafit.steps.paths import PathPolicy

pytestmark = [pytest.mark.anyio]

type Listed = list[tuple[str, tuple[str, ...], str]]
"""A listing as a test writes it by hand: content id, parents and operation."""

NOON: Final = datetime(2026, 12, 20, 12, 0, tzinfo=UTC)
ENVELOPE: Final = re.compile(
    rb'\{"body":(\{.*\}),"doc_type":"([a-z_]+)","schema_version":"(\d+)-\d+-\d+"\}', re.DOTALL
)
"""The canonical envelope: sorted keys, no white space (RFC 8785)."""


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture(autouse=True)
def _unbound(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(PROJECT_ENV, raising=False)


def id_of_bytes(data: bytes) -> str:
    """Recompute a content id from stored bytes, without the product's hash function.

    Args:
        data (bytes): The canonical envelope.

    Returns:
        str: ``sha256:`` and the digest of domain, document type, MODEL and body.
    """
    found = ENVELOPE.fullmatch(data)
    assert found is not None
    body, doc_type, model = found.groups()
    preimage = b"\n".join((b"spectrafit/content/v1", doc_type, model, body))
    return "sha256:" + hashlib.sha256(preimage).hexdigest()


def listed(found: DatasetRevisions) -> Listed:
    return [(r.content_id, r.parents, r.operation) for r in found.revisions]


def smooth(session: ProjectSession, source: str, window: int) -> PreparedSignal:
    return sf.smooth(source=source, method=MovingAverage(window=window), project=session).signal


SOURCE: Final = {"shift_t0": "k", "calibrate_velocity": "sample"}
"""The signal a prepare kind changes, where it is not ``a``: these two need an axis of their own."""
SECOND: Final = {"combine": "b", "merge": "b", "calibrate_velocity": "iron"}
"""The second parent of the kinds that have two."""


def earlier_change(session: ProjectSession, kind: str, source: str) -> PreparedSignal:
    """Make a first revision that the step of a kind does not make.

    Returns:
        PreparedSignal: A smoothed signal, or a shifted one on the delay axis, which is not
            uniform and so cannot be smoothed.
    """
    if kind == "shift_t0":
        return sf.shift_t0(source=source, shift_ps=0.25, project=session).signal
    return smooth(session, source, 3)


def again(session: ProjectSession) -> ProjectSession:
    """Open the project as another process would: with none of the documents it made.

    Returns:
        ProjectSession: A new session on the same folder.
    """
    return open_project(session.project.root, policy=PathPolicy.STRICT)


def files(session: ProjectSession) -> dict[str, bytes]:
    """Read every file of the object store.

    Returns:
        dict[str, bytes]: The bytes by file name.
    """
    return {path.name: path.read_bytes() for path in session.store.root.rglob("*.json")}


def test_a_listing_gives_each_revision_with_its_id_parent_and_operation(tmp_path: Path) -> None:
    """A chain, a branch and a merge on ``a``; the dataset of ``k`` is another one."""
    session, ids = _fresh_project(tmp_path, "project")
    a, b = ids["a"], ids["b"]
    first = id_of_bytes(dump_envelope(smooth(session, a, 3)))
    NOTEBOOK["shift_t0"](ids, session)
    second = id_of_bytes(dump_envelope(NOTEBOOK["despike"]({**ids, "a": first}, session)))
    branch = id_of_bytes(dump_envelope(NOTEBOOK["mask"](ids, session)))
    merged = sf.merge(sources=(b, second), weighting="equal", project=session).signal
    joined = id_of_bytes(dump_envelope(merged))
    of_a = [
        (first, (a,), "smooth"),
        (second, (first,), "despike"),
        (branch, (a,), "mask"),
        (joined, (b, second), "merge"),
    ]
    for named in (a, first, second, branch):
        assert listed(sf.dataset_revisions(source=named, project=session)) == [
            (a, (), "read"),
            *of_a,
        ]
    assert listed(sf.dataset_revisions(source=b, project=session)) == [
        (b, (), "read"),
        (joined, (b, second), "merge"),
    ]
    assert listed(sf.dataset_revisions(source=joined, project=session)) == [
        (b, (), "read"),
        (a, (), "read"),
        *of_a,
    ]


def test_the_plan_hash_of_a_revision_is_its_operation_in_the_log_and_the_signal(
    tmp_path: Path,
) -> None:
    session, ids = _fresh_project(tmp_path, "project")
    made = smooth(session, ids["a"], 3)
    root, revision = dataset_revisions(session, ids["a"]).revisions
    assert root.plan_hash is None
    assert revision.plan_hash == made.operation.digest
    assert revision.plan_hash == session.operations.entries()[-1].plan_hash


@pytest.mark.parametrize("kind", REGISTERED)
def test_a_change_adds_one_revision_and_old_ones_keep_their_bytes(
    kind: str, tmp_path: Path
) -> None:
    """Every prepare kind, on a dataset that has a revision already.

    The change adds exactly 1 revision and changes 0; a note and each QC state add 0; a fresh
    session reads each revision as the bytes it had when it was made, and those bytes hash to
    its id. Equal content in two projects has equal ids, which no counter gives.
    """
    session, ids = _fresh_project(tmp_path, "project")
    source = ids[SOURCE.get(kind, "a")]
    raw_bytes = dump_envelope(SIGNALS[SOURCE.get(kind, "a")])
    earlier = dump_envelope(earlier_change(session, kind, source))
    before = dataset_revisions(session, source)
    original = {source: raw_bytes, id_of_bytes(earlier): earlier}
    assert {r.content_id for r in before.revisions} == set(original)
    stored = files(session)

    changed = dump_envelope(NOTEBOOK[kind](ids, session))
    after = dataset_revisions(session, source)
    assert len(after.revisions) == len(before.revisions) + 1
    assert after.revisions[:-1] == before.revisions
    assert after.revisions[-1].content_id == id_of_bytes(changed)
    original[id_of_bytes(changed)] = changed
    assert len(original) == len(after.revisions)
    assert files(session) == stored

    log = AnnotationLog(path=session.project.root / "annotations.jsonl")
    for revision in after.revisions:
        target = revision.content_id
        log.append(Note(target=target, author="a", created=NOON, text="a note"))
        for state in ("passed", "failed", "superseded", "unchecked"):
            decision = DecideQc(target=target, state=state, author="a", created=NOON, reason="why")
            session.operations.append(origin="human", step=decision)
            assert qc_state(session.operations.entries(), target) == state
            assert dataset_revisions(session, source) == after
    assert files(session) == stored

    fresh = again(session)
    assert dataset_revisions(fresh, source) == after
    for content_id, data in original.items():
        read = read_revision(again(session), content_id)
        assert read == data
        assert id_of_bytes(read) == content_id

    other, _ = _fresh_project(tmp_path, "other")
    NOTEBOOK[kind](ids, other)
    assert dataset_revisions(other, source).revisions[-1].content_id == id_of_bytes(changed)


@pytest.mark.parametrize("kind", REGISTERED)
async def test_listing_and_change_are_the_same_at_every_door(
    kind: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """One change per door in its own project, then each project listed by all four callers."""
    cli_root, ids, cli_id = _cli(tmp_path, kind, capsys)
    notebook, _ = _fresh_project(tmp_path, "notebook")
    notebook_id = id_of_bytes(dump_envelope(NOTEBOOK[kind](ids, notebook)))
    mcp, _, mcp_id = await _mcp(tmp_path, kind)
    assert cli_id == notebook_id == mcp_id

    source = ids[SOURCE.get(kind, "a")]
    parents = (source, ids[SECOND[kind]]) if kind in SECOND else (source,)
    expected = [(source, (), "read"), (notebook_id, parents, kind)]
    texts: set[str] = set()
    for root in (cli_root, notebook.project.root, mcp.project.root):
        session = open_project(root, policy=PathPolicy.STRICT)
        found = dataset_revisions(session, source)
        assert listed(found) == expected
        texts.add(found.model_dump_json())
        texts.add(sf.dataset_revisions(source=source, project=session).model_dump_json())
        arguments = ["project", "dataset-revisions", "--source", source, "--project", str(root)]
        assert run_cli(app, [*arguments, "--json"]) == codes.OK
        texts.add(capsys.readouterr().out.strip())
        async with Client(build_server(project=session)) as client:
            answer = await client.call_tool(
                "project_dataset_revisions", {"step": {"source": source}}
            )
        shown = DatasetRevisions.model_validate_json(json.dumps(answer.structured_content))
        texts.add(shown.model_dump_json())
    assert len(texts) == 1


async def test_a_preview_at_mcp_is_no_revision_until_it_is_committed(tmp_path: Path) -> None:
    session, ids = _fresh_project(tmp_path, "mcp")
    step: JsonValue = {"source": ids["a"], "method": {"method": "gaussian", "sigma_points": 1.5}}
    async with Client(build_server(project=session)) as client:
        shown = await client.call_tool("prep_smooth", {"step": step})
    assert shown.structured_content is not None
    previewed = str(shown.structured_content["content_id"])
    assert listed(dataset_revisions(session, ids["a"])) == [(ids["a"], (), "read")]
    with pytest.raises(LineageError, match="no prepare step records it"):
        dataset_revisions(session, previewed)
    sf.smooth(source=ids["a"], method=GaussianKernel(sigma_points=1.5), project=session)
    assert dataset_revisions(session, previewed).revisions[-1].content_id == previewed


def test_a_label_names_the_dataset_of_a_file(tmp_path: Path) -> None:
    root = tmp_path / "project"
    root.mkdir()
    sf.init_project(root)
    (root / "scan.csv").write_text("energy,mu\n1,0.5\n2,0.7\n3,0.6\n", encoding="utf-8")
    options = {
        "table": {"delimiter": ",", "header_rows": 1},
        "axis_unit": "eV",
        "value_unit": "a.u.",
    }
    read = ["read", "read", "--path", "scan.csv", "--options", json.dumps(options)]
    assert run_cli(app, [*read, "--project", str(root), "--yes"]) == codes.OK
    session = sf.open_project(root)
    found = sf.dataset_revisions(source="mu", project=session)
    ((content_id, parents, operation),) = listed(found)
    assert (parents, operation) == ((), "read")
    assert id_of_bytes(read_revision(session, content_id)) == content_id


def test_the_same_step_again_is_the_same_revision(tmp_path: Path) -> None:
    session, ids = _fresh_project(tmp_path, "project")
    smooth(session, ids["a"], 3)
    once = dataset_revisions(session, ids["a"])
    smooth(session, ids["a"], 3)
    assert len(session.operations.entries()) == 2
    assert dataset_revisions(session, ids["a"]) == once


def test_a_fit_and_a_commit_add_no_revision_and_a_result_is_none(tmp_path: Path) -> None:
    session, _ = _fresh_project(tmp_path, "project")
    x = np.linspace(0.0, 1.0, 30)
    noise = np.random.default_rng(4).normal(0.0, 0.01, x.size)
    source = session.store.put(raw(x, 1.0 + 2.0 * x + noise, np.full(x.size, 0.01)))
    changed = smooth(session, source, 3)
    before = dataset_revisions(session, source)
    line = LinearBackground(
        id="l", slope=ParameterSpec(value=1.0), intercept=ParameterSpec(value=0.0)
    )
    result_id = sf.fit(source=source, model=FitModel(components=(line,)), project=session).result_id
    assert result_id is not None
    sf.commit(target=result_id, project=session)
    sf.commit(target=before.revisions[-1].content_id, project=session)
    assert dataset_revisions(session, source) == before
    kept = read_revision(again(session), before.revisions[-1].content_id)
    assert kept == dump_envelope(changed)
    for refused in (dataset_revisions, read_revision):
        with pytest.raises(LineageError, match="is a modelled_result, not a revision"):
            refused(session, result_id)


def test_a_stored_signal_without_a_line_in_the_log_names_its_own_parents(tmp_path: Path) -> None:
    """A library user can store a prepared signal directly; the log then knows nothing of it."""
    made, ids = _fresh_project(tmp_path, "made")
    first = smooth(made, ids["a"], 3)
    session, _ = _fresh_project(tmp_path, "project")
    stored = session.store.put(first)
    last = id_of_bytes(dump_envelope(smooth(session, stored, 5)))
    found = dataset_revisions(session, last)
    assert listed(found) == [
        (ids["a"], (), "read"),
        (stored, (ids["a"],), "smooth"),
        (last, (stored,), "smooth"),
    ]
    assert found.revisions[1].plan_hash == first.operation.digest
    for named in (ids["a"], stored):
        assert dataset_revisions(session, named) == found
    assert found.unread_lines == ()


def _rewrite(session: ProjectSession, **changed: JsonValue) -> None:
    """Change fields of the last line of the operation log on disk.

    Args:
        session (ProjectSession): The project.
        **changed (JsonValue): The new field values.
    """
    path = session.operations.path
    *kept, last = path.read_text(encoding="utf-8").splitlines()
    line = json.dumps({**json.loads(last), **changed})
    path.write_text("\n".join([*kept, line]) + "\n", encoding="utf-8")


def test_two_stored_signals_in_a_row_lead_back_to_their_dataset(tmp_path: Path) -> None:
    made, ids = _fresh_project(tmp_path, "made")
    first = smooth(made, ids["a"], 3)
    second = smooth(made, id_of_bytes(dump_envelope(first)), 5)
    session, _ = _fresh_project(tmp_path, "project")
    one, two = session.store.put(first), session.store.put(second)
    last = id_of_bytes(dump_envelope(smooth(session, two, 7)))
    for named in (ids["a"], one, two, last):
        found = dataset_revisions(session, named)
        assert found.unread_lines == ()
        assert sorted(listed(found)) == sorted(
            [
                (ids["a"], (), "read"),
                (one, (ids["a"],), "smooth"),
                (two, (one,), "smooth"),
                (last, (two,), "smooth"),
            ]
        )


def _drop_line(session: ProjectSession, number: int) -> None:
    """Delete one line of the operation log on disk.

    Args:
        session (ProjectSession): The project.
        number (int): Its 1-based position.
    """
    path = session.operations.path
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    path.write_text("".join(lines[: number - 1] + lines[number:]), encoding="utf-8")


async def test_a_committed_change_of_an_unrecorded_preview_is_named_as_unread(
    tmp_path: Path,
) -> None:
    """An agent commits a step on a preview; an old line elsewhere in the log lets it pass.

    The preview X of ``a`` is recorded nowhere, so nothing says that the change belongs to
    ``a``: each listing names its line, until the step that makes X is committed.
    """
    session, ids = _fresh_project(tmp_path, "mcp")
    smooth(session, ids["b"], 3)
    _rewrite(session, format=2, result_ids=[])
    first: JsonValue = {"source": ids["a"], "method": {"method": "moving_average", "window": 3}}
    async with Client(
        build_server(project=session, gate=ApprovalGate(agent_commits=True))
    ) as client:
        shown = await client.call_tool("prep_smooth", {"step": first})
        assert shown.structured_content is not None
        preview = str(shown.structured_content["content_id"])
        second = Smooth(source=preview, method=MovingAverage(window=5))
        file_proposal(session, second)
        arguments: dict[str, JsonValue] = {"step": json.loads(second.model_dump_json())}
        dry = await client.call_tool("prep_smooth_commit", arguments)
        assert dry.structured_content is not None
        token = dry.structured_content["confirm_token"]
        await client.call_tool("prep_smooth_commit", {**arguments, "confirm_token": token})
        answer = await client.call_tool("project_dataset_revisions", {"step": {"source": ids["a"]}})
    line = session.operations.entries()[-1]
    found = DatasetRevisions.model_validate_json(json.dumps(answer.structured_content))
    assert listed(found) == [(ids["a"], (), "read")]
    assert found.unread_lines == (line.operation_id,)
    assert dataset_revisions(session, ids["b"]).unread_lines == (1, line.operation_id)

    smooth(session, ids["a"], 3)
    renewed = dataset_revisions(session, ids["a"])
    assert renewed.unread_lines == ()
    assert {(i, parents) for i, parents, _ in listed(renewed)} == {
        (ids["a"], ()),
        (preview, (ids["a"],)),
        (line.result_ids[0], (preview,)),
    }


@pytest.mark.parametrize(
    ("dropped", "kept", "unread"),
    [(1, 0, (2, 3)), (2, 1, (3,)), (3, 2, ())],
    ids=["first", "middle", "last"],
)
def test_revisions_behind_a_deleted_line_are_named_as_unread(
    dropped: int, kept: int, unread: tuple[int, ...], tmp_path: Path
) -> None:
    """A chain of 3 changes, one line deleted; a deleted last line leaves no trace."""
    session, ids = _fresh_project(tmp_path, "project")
    chain = [ids["a"]]
    for window in (3, 5, 7):
        chain.append(id_of_bytes(dump_envelope(smooth(session, chain[-1], window))))
    _drop_line(session, dropped)
    found = dataset_revisions(session, ids["a"])
    assert [i for i, _, _ in listed(found)] == chain[: kept + 1]
    assert found.unread_lines == unread
    if unread:
        with pytest.raises(LineageError, match="no prepare step records it"):
            dataset_revisions(session, chain[-1])


@pytest.mark.parametrize("kind", ["smooth", "step_of_a_removed_plugin"])
def test_an_old_line_behind_a_deleted_one_is_named_as_unread(kind: str, tmp_path: Path) -> None:
    """The line neither says what it made nor names a listed revision."""
    session, ids = _fresh_project(tmp_path, "project")
    smooth(session, id_of_bytes(dump_envelope(smooth(session, ids["a"], 3))), 5)
    _rewrite(session, format=2, result_ids=[], kind=kind)
    _drop_line(session, 1)
    assert dataset_revisions(session, ids["a"]).unread_lines == (2,)


def test_two_old_lines_with_one_operation_id_are_both_seen(tmp_path: Path) -> None:
    """An append after a deleted line gives an id a second time."""
    session, ids = _fresh_project(tmp_path, "project")
    for name in ("a", "b"):
        smooth(session, ids[name], 3)
        _rewrite(session, operation_id=1, format=2, result_ids=[])
    for name in ("a", "b"):
        assert dataset_revisions(session, ids[name]).unread_lines == (1,)


def test_a_merge_with_an_unrecorded_signal_is_listed_and_named_as_unread(tmp_path: Path) -> None:
    """Nothing says whether the other signal is a revision of ``a`` too."""
    session, ids = _fresh_project(tmp_path, "project")
    other = id_of_bytes(dump_envelope(smooth(session, ids["b"], 3)))
    merged = sf.merge(sources=(ids["a"], other), weighting="equal", project=session).signal
    _drop_line(session, 1)
    found = dataset_revisions(session, ids["a"])
    assert listed(found)[1:] == [(id_of_bytes(dump_envelope(merged)), (ids["a"], other), "merge")]
    assert found.unread_lines == (2,)


@given(
    inputs=st.lists(
        st.lists(st.integers(0, 12), min_size=1, max_size=2, unique=True), min_size=1, max_size=10
    ),
    gone=st.sets(st.integers(1, 10)),
    fits=st.sets(st.integers(1, 10)),
)
@settings(max_examples=60, deadline=None)
def test_every_line_is_listed_or_named_as_unread(
    inputs: list[list[int]], gone: set[int], fits: set[int]
) -> None:
    """Hand-written merges and fits on ``a`` and ``b`` with any lines deleted, against a model.

    The model gives each line the set of origins of its inputs: a raw signal, or ``lost`` for
    the product of a deleted line. A merge is listed with each raw signal it comes from, and
    each listing names it as unread if it comes from a lost signal. A fit makes no revision;
    every listing names it as unread if its source is lost. The result id a fit records is
    stored nowhere, and is no signal.
    """
    with tempfile.TemporaryDirectory() as folder:
        init_project(Path(folder))
        session = open_project(Path(folder), policy=PathPolicy.STRICT)
        ids = [session.store.put(SIGNALS[name]) for name in ("a", "b")]
        origins: dict[str, set[str]] = {i: {i} for i in ids}
        line_of: dict[str, int] = {}
        fitted: list[int] = []
        lines: list[str] = []
        for number, picks in enumerate(inputs, start=1):
            parents = list(dict.fromkeys(ids[pick % len(ids)] for pick in picks))
            made = "sha256:" + hashlib.sha256(str(number).encode()).hexdigest()
            ids.append(made)
            if number in gone:
                origins[made] = {"lost"}
                continue
            if number in fits:
                ids.pop()
                if "lost" in origins[parents[0]]:
                    fitted.append(number)
                parameters: JsonValue = {"source": parents[0], "model": {}}
            else:
                origins[made] = set[str]().union(*(origins[i] for i in parents))
                line_of[made] = number
                parameters = {"sources": parents}
            line = Operation(
                operation_id=number,
                origin="human",
                kind="fit" if number in fits else "merge",
                plan_hash=made,
                parameters_json=json.dumps(parameters),
                result_ids=(made,),
            )
            lines.append(line.model_dump_json() + "\n")
        session.operations.path.write_text("".join(lines), encoding="utf-8")
        for root in ids[:2]:
            found = dataset_revisions(session, root)
            assert [r.content_id for r in found.revisions] == [
                root,
                *(i for i in line_of if root in origins[i]),
            ]
            assert found.unread_lines == tuple(
                sorted(
                    [*(number for i, number in line_of.items() if "lost" in origins[i]), *fitted]
                )
            )


def test_a_damaged_signal_of_another_dataset_is_unread_and_stops_no_listing(
    tmp_path: Path,
) -> None:
    made, ids = _fresh_project(tmp_path, "made")
    first = smooth(made, ids["b"], 3)
    session, _ = _fresh_project(tmp_path, "project")
    stored = session.store.put(first)
    smooth(session, stored, 5)
    assert dataset_revisions(session, ids["a"]).unread_lines == ()
    path = session.store.object_path(stored)
    path.write_bytes(path.read_bytes()[:-9])
    assert dataset_revisions(session, ids["a"]).unread_lines == (1,)
    with pytest.raises(StoreError, match="damaged"):
        dataset_revisions(session, stored)


def test_an_old_line_that_names_a_result_belongs_to_no_dataset(tmp_path: Path) -> None:
    session, ids = _fresh_project(tmp_path, "project")
    x = np.linspace(0.0, 1.0, 30)
    source = session.store.put(raw(x, 1.0 + x + 0.01 * np.cos(40.0 * x), np.full(x.size, 0.01)))
    line = LinearBackground(
        id="l", slope=ParameterSpec(value=1.0), intercept=ParameterSpec(value=0.0)
    )
    result_id = sf.fit(source=source, model=FitModel(components=(line,)), project=session).result_id
    assert result_id is not None
    sf.commit(target=result_id, project=session)
    _rewrite(session, format=2, result_ids=[], kind="step_of_a_removed_plugin")
    assert dataset_revisions(session, ids["a"]).unread_lines == ()


def masked(session: ProjectSession, source: str) -> PreparedSignal:
    """Clip a signal: a prepared signal whose sigma stays uncorrelated, so it can be fitted.

    Returns:
        PreparedSignal: The clipped signal.
    """
    return sf.mask(
        source=source, methods=(ValueRange(hi=1.0),), reason="clip", project=session
    ).signal


def fit_line(session: ProjectSession, source: str) -> None:
    line = LinearBackground(
        id="l", slope=ParameterSpec(value=1.0), intercept=ParameterSpec(value=0.0)
    )
    sf.fit(source=source, model=FitModel(components=(line,)), project=session)


def test_a_stored_signal_only_a_fit_uses_is_listed_with_its_dataset(tmp_path: Path) -> None:
    """A library user stores a prepared signal and fits it; no prepare line names it."""
    made, ids = _fresh_project(tmp_path, "made")
    clipped = masked(made, ids["a"])
    session, _ = _fresh_project(tmp_path, "project")
    stored = session.store.put(clipped)
    fit_line(session, stored)
    assert [line.kind for line in session.operations.entries()] == ["fit"]
    found = dataset_revisions(session, ids["a"])
    assert listed(found) == [(ids["a"], (), "read"), (stored, (ids["a"],), "mask")]
    assert found.revisions[1].plan_hash == clipped.operation.digest
    assert found.unread_lines == ()
    assert dataset_revisions(session, stored) == found
    assert dataset_revisions(session, ids["b"]) == DatasetRevisions(
        revisions=(DatasetRev(content_id=ids["b"], parents=(), operation="read", plan_hash=None),)
    )


def test_a_committed_signal_whose_line_was_deleted_is_listed_from_the_store(
    tmp_path: Path,
) -> None:
    """Line 1 makes a signal, line 2 commits it, line 1 is deleted: only the commit names it."""
    session, ids = _fresh_project(tmp_path, "project")
    made = id_of_bytes(dump_envelope(smooth(session, ids["a"], 3)))
    sf.commit(target=made, project=session)
    assert [line.kind for line in session.operations.entries()] == ["smooth", "commit"]
    plan = session.operations.entries()[0].plan_hash
    _drop_line(session, 1)
    found = dataset_revisions(session, ids["a"])
    assert listed(found) == [(ids["a"], (), "read"), (made, (ids["a"],), "smooth")]
    assert found.revisions[1].plan_hash == plan
    assert found.unread_lines == ()


def test_a_line_that_uses_a_signal_nobody_holds_is_named_by_every_listing(tmp_path: Path) -> None:
    """A fit uses a stored signal and a commit stores one; both objects are deleted later.

    Neither signal is stored any more nor made by a line, so its dataset is unknown. A result id
    a fit line records is no signal and names nothing.
    """
    made, ids = _fresh_project(tmp_path, "made")
    session, _ = _fresh_project(tmp_path, "project")
    fitted = session.store.put(masked(made, ids["a"]))
    fit_line(session, ids["b"])
    fit_line(session, fitted)
    committed = id_of_bytes(dump_envelope(smooth(session, ids["b"], 3)))
    sf.commit(target=committed, project=session)
    assert [line.kind for line in session.operations.entries()] == [
        "fit",
        "fit",
        "smooth",
        "commit",
    ]
    _drop_line(session, 3)
    for name in ("a", "b"):
        assert dataset_revisions(session, ids[name]).unread_lines == ()
    session.store.object_path(fitted).unlink()
    for name in ("a", "b", "k"):
        assert dataset_revisions(session, ids[name]).unread_lines == (2,)
    session.store.object_path(committed).unlink()
    for name in ("a", "b", "k"):
        assert dataset_revisions(session, ids[name]).unread_lines == (2, 4)


def test_a_line_that_names_a_result_no_object_holds_is_no_unread_line(tmp_path: Path) -> None:
    """A fit records its result; a commit that names it later names no signal of a dataset."""
    session, ids = _fresh_project(tmp_path, "project")
    fit_line(session, ids["b"])
    (result_id,) = session.operations.entries()[-1].result_ids
    sf.commit(target=result_id, project=session)
    session.store.object_path(result_id).unlink()
    assert [line.kind for line in session.operations.entries()] == ["fit", "commit"]
    for name in ("a", "b"):
        assert dataset_revisions(session, ids[name]).unread_lines == ()


def test_a_fit_on_a_raw_signal_no_object_holds_any_more_is_named_by_every_listing(
    tmp_path: Path,
) -> None:
    """A read line records the raw signal as its result; that makes it no fit result."""
    session, ids = _fresh_project(tmp_path, "project")
    read = Operation(
        operation_id=1,
        origin="human",
        kind="read",
        plan_hash="sha256:" + "1" * 64,
        parameters_json=json.dumps({"path": "b.csv"}),
        result_ids=(ids["b"],),
    )
    session.operations.path.write_text(read.model_dump_json() + "\n", encoding="utf-8")
    fit_line(session, ids["b"])
    assert [line.kind for line in session.operations.entries()] == ["read", "fit"]
    assert dataset_revisions(session, ids["a"]).unread_lines == ()
    session.store.object_path(ids["b"]).unlink()
    for name in ("a", "k"):
        assert dataset_revisions(session, ids[name]).unread_lines == (2,)


def test_a_fit_on_a_rebuilt_signal_no_object_holds_any_more_is_named_by_every_listing(
    tmp_path: Path,
) -> None:
    """A replay records the signal it rebuilt as its result; that makes it no fit result."""
    made, ids = _fresh_project(tmp_path, "made")
    session, _ = _fresh_project(tmp_path, "project")
    rebuilt = session.store.put(masked(made, ids["a"]))
    replay = Operation(
        operation_id=1,
        origin="human",
        kind="replay",
        plan_hash="sha256:" + "1" * 64,
        parameters_json=json.dumps({"target": rebuilt, "replaces": [ids["k"]]}),
        result_ids=(rebuilt,),
    )
    session.operations.path.write_text(replay.model_dump_json() + "\n", encoding="utf-8")
    fit_line(session, rebuilt)
    assert [line.kind for line in session.operations.entries()] == ["replay", "fit"]
    found = dataset_revisions(session, ids["a"])
    assert (listed(found), found.unread_lines) == (
        [(ids["a"], (), "read"), (rebuilt, (ids["a"],), "mask")],
        (),
    )
    session.store.object_path(rebuilt).unlink()
    for name in ("a", "b"):
        assert dataset_revisions(session, ids[name]).unread_lines == (1, 2)


def test_a_listing_reads_no_body_of_a_raw_signal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A raw signal may hold a million points; its type is the end of its envelope."""
    session, ids = _fresh_project(tmp_path, "project")
    smooth(session, ids["a"], 3)
    smooth(session, ids["b"], 3)
    expected = dataset_revisions(session, ids["a"])

    def refuse(self: ObjectStore, content_id: str) -> bytes:
        message = f"the listing read {content_id} from {self.root}"
        raise AssertionError(message)

    monkeypatch.setattr(ObjectStore, "_read_verified", refuse)
    assert dataset_revisions(session, ids["a"]) == expected


def test_a_missing_raw_signal_is_refused_with_what_restores_it(tmp_path: Path) -> None:
    session, ids = _fresh_project(tmp_path, "project")
    made = id_of_bytes(dump_envelope(smooth(session, ids["a"], 3)))
    session.store.object_path(ids["a"]).unlink()
    with pytest.raises(LineageError, match="read its file again"):
        dataset_revisions(session, made)


def test_the_stored_type_is_read_from_the_end_of_the_envelope(tmp_path: Path) -> None:
    session, ids = _fresh_project(tmp_path, "project")
    assert session.store.stored_type(ids["a"]) == "raw_signal"
    prepared = session.store.put(smooth(session, ids["a"], 3))
    assert session.store.stored_type(prepared) == "prepared_signal"
    assert session.store.stored_type("sha256:" + "0" * 64) is None
    path = session.store.object_path(ids["a"])
    for damaged in (b"", path.read_bytes()[:-1], path.read_bytes() + b"\n"):
        path.write_bytes(damaged)
        assert session.store.stored_type(ids["a"]) is None


@pytest.mark.parametrize(
    "changed",
    [{"kind": "step_of_a_removed_plugin"}, {"format": 2, "result_ids": []}],
    ids=["unknown-kind", "before-ids"],
)
def test_a_line_that_cannot_tell_its_revision_is_named_until_it_is_committed_again(
    changed: dict[str, JsonValue], tmp_path: Path
) -> None:
    session, ids = _fresh_project(tmp_path, "project")
    smooth(session, ids["a"], 3)
    smooth(session, ids["b"], 3)
    smooth(session, ids["a"], 5)
    _rewrite(session, **changed)
    found = dataset_revisions(session, ids["a"])
    assert len(found.revisions) == 2
    assert found.unread_lines == (3,)
    assert dataset_revisions(session, ids["b"]).unread_lines == ()
    smooth(session, ids["a"], 5)
    renewed = dataset_revisions(session, ids["a"])
    assert (len(renewed.revisions), renewed.unread_lines) == (3, ())


def test_a_damaged_line_is_a_log_error(tmp_path: Path) -> None:
    session, ids = _fresh_project(tmp_path, "project")
    smooth(session, ids["a"], 3)
    for parameters in ("no json", '{"source": "no id"}'):
        _rewrite(session, parameters_json=parameters)
        with pytest.raises(LogError, match="line 1 holds no valid smooth"):
            dataset_revisions(session, ids["a"])


def test_parents_that_lead_to_no_raw_signal_are_refused(tmp_path: Path) -> None:
    session, ids = _fresh_project(tmp_path, "project")
    made = id_of_bytes(dump_envelope(smooth(session, ids["a"], 3)))
    _rewrite(session, parameters_json=json.dumps({"source": made}))
    with pytest.raises(LineageError, match="lead to no raw signal"):
        dataset_revisions(session, made)


def test_changed_bytes_are_refused_not_returned(tmp_path: Path) -> None:
    session, ids = _fresh_project(tmp_path, "project")
    made = id_of_bytes(dump_envelope(smooth(session, ids["a"], 3)))
    smooth(session, ids["a"], 5)
    moved = "sha256:" + "12" * 32
    _rewrite(session, result_ids=[moved])
    with pytest.raises(LineageError, match="no longer makes it"):
        read_revision(again(session), moved)
    path = session.store.object_path(ids["a"])
    path.write_bytes(path.read_bytes().replace(b"raw/scan.dat", b"raw/scam.dat"))
    with pytest.raises(StoreError, match="damaged"):
        read_revision(session, ids["a"])
    with pytest.raises(LineageError):
        read_revision(again(session), "sha256:" + "0" * 64)
    assert id_of_bytes(read_revision(session, made)) == made


def test_unbound_is_refused_with_the_setup_code(capsys: pytest.CaptureFixture[str]) -> None:
    source = "sha256:" + "ab" * 32
    with pytest.raises(ProjectBindingError, match="only from a bound project"):
        run_step(ListDatasetRevisions(source=source), DatasetRevisions, None)
    assert run_cli(app, ["project", "dataset-revisions", "--source", source]) == codes.SETUP
    assert "only from a bound project" in capsys.readouterr().err


class RevisionMachine(RuleBasedStateMachine):
    """Random sessions on two raw signals against a naive model: a list of (id, parents)."""

    def __init__(self) -> None:
        """Start with an empty folder and an empty model."""
        super().__init__()
        self.folder = Path(tempfile.mkdtemp())
        self.ids: Ids = {}
        self.made: list[tuple[str, tuple[str, ...]]] = []
        self.bytes: dict[str, bytes] = {}

    @initialize()
    def start(self) -> None:
        """Open a project that holds the two raw signals."""
        init_project(self.folder)
        self.session = open_project(self.folder, policy=PathPolicy.STRICT)
        for name in ("a", "b"):
            self.ids[name] = self.session.store.put(SIGNALS[name])
            self.bytes[self.ids[name]] = dump_envelope(SIGNALS[name])

    def known(self, index: int) -> str:
        """Pick a signal of the project.

        Returns:
            str: Its content id.
        """
        every = [*self.ids.values(), *(i for i, _ in self.made)]
        return every[index % len(every)]

    def keep(self, signal: PreparedSignal, parents: tuple[str, ...]) -> None:
        """Enter what a change returned into the model."""
        data = dump_envelope(signal)
        content_id = id_of_bytes(data)
        if content_id not in self.bytes:
            self.made.append((content_id, parents))
        self.bytes[content_id] = data

    @rule(index=st.integers(0, 20), window=st.sampled_from((3, 5)))
    def change(self, index: int, window: int) -> None:
        """Smooth any revision; the same step twice is one revision."""
        source = self.known(index)
        self.keep(smooth(self.session, source, window), (source,))

    @rule(one=st.integers(0, 20), other=st.integers(0, 20))
    def join(self, one: int, other: int) -> None:
        """Merge two different revisions, of one dataset or of both."""
        sources = (self.known(one), self.known(other))
        if sources[0] != sources[1]:
            merged = sf.merge(sources=sources, weighting="equal", project=self.session)
            self.keep(merged.signal, sources)

    @rule(index=st.integers(0, 20))
    def preview(self, index: int) -> None:
        """Run a step as a view, as an agent does before it proposes."""
        step = Smooth(source=self.known(index), method=GaussianKernel(sigma_points=2.0))
        run_view_step(step, type(step).output_model, project=self.session, door="mcp")

    @rule()
    def reopen(self) -> None:
        """Continue in a process that holds no document."""
        self.session = again(self.session)

    @precondition(lambda self: bool(self.made))
    @rule(index=st.integers(0, 20))
    def read_back(self, index: int) -> None:
        """Read any revision in a fresh process as the bytes it was made with."""
        content_id = self.known(index)
        assert read_revision(again(self.session), content_id) == self.bytes[content_id]

    @invariant()
    def the_listing_is_the_family_of_the_model(self) -> None:
        """Each dataset lists the raw signal and its descendants, in order."""
        for name in self.ids:
            family = [self.ids[name]]
            expected: Listed = [(self.ids[name], (), "read")]
            for content_id, parents in self.made:
                if set(parents) & set(family):
                    family.append(content_id)
                    expected.append(
                        (content_id, parents, "smooth" if len(parents) == 1 else "merge")
                    )
            found = dataset_revisions(self.session, self.ids[name])
            assert listed(found) == expected
            assert found.unread_lines == ()

    @override
    def teardown(self) -> None:
        shutil.rmtree(self.folder)


TestRevisionMachine = RevisionMachine.TestCase
TestRevisionMachine.settings = settings(max_examples=25, stateful_step_count=8, deadline=None)


def test_a_revision_is_frozen() -> None:
    revision = DatasetRev(
        content_id="sha256:" + "ab" * 32, parents=(), operation="read", plan_hash=None
    )
    with pytest.raises(ValueError, match="frozen"):
        revision.operation = "smooth"  # ty: ignore[invalid-assignment]  the test writes it on purpose


def test_every_prepare_kind_has_a_case() -> None:
    assert set(CASES) == set(NOTEBOOK) == set(REGISTERED)
