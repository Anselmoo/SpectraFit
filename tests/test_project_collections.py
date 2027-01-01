"""Collections, snapshots and the project index.

The oracles are not the code under test: content ids are recomputed from raw bytes with `hashlib`
and the content-id preimage, the expected search results come from a scan that opens every object
file with `json`, and the checksums are read by the rules of ``sha256sum -c``.
"""

import errno
import gc
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import shutil
import sys
import tempfile
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Final, override

import pytest
from fastmcp import Client
from hypothesis import settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, initialize, invariant, precondition, rule
from pydantic import JsonValue, TypeAdapter, ValidationError
from tests.agent_proposals import file_tool_proposal
from tests.prep_signals import raw
from tests.test_dataset_revisions import again, id_of_bytes, smooth
from tests.test_recipe_doors import SIGNALS, Ids, _fresh_project

import spectrafit as sf
from spectrafit.cli import _exit_codes as codes
from spectrafit.cli import app, run_cli
from spectrafit.errors import SpectraFitError, describe
from spectrafit.mcp import build_server
from spectrafit.model.components import FitModel, LinearBackground, ParameterSpec
from spectrafit.model.expression_check import ExpressionCheckStep
from spectrafit.prep.base import ReportedPreview
from spectrafit.prep.smooth import MovingAverage, Smooth, SmoothReport
from spectrafit.project import REGISTRY, document_index, snapshots
from spectrafit.project.approval import ApprovalGate, DryRun, HumanApproval
from spectrafit.project.collection_steps import (
    MAX_MEMBERS,
    CollectionError,
    MoveMember,
    NewCollection,
    project_collections,
)
from spectrafit.project.document_index import find_documents, refresh_index
from spectrafit.project.hashing import NUMERICS_EPOCH
from spectrafit.project.operation_log import LogCheck, Operation, OperationLog, Origin
from spectrafit.project.operations import PlanChangedError, commit_step, run_view_step
from spectrafit.project.session import PROJECT_ENV, ProjectBindingError, ProjectSession
from spectrafit.project.snapshots import (
    SnapshotError,
    TakeSnapshot,
    read_frozen,
    read_snapshot,
)
from spectrafit.project.store import ObjectStore, StoreError
from spectrafit.project.tiers import PreparedSignal
from spectrafit.schema import dump_envelope
from spectrafit.steps import Step, run_step

pytestmark = [pytest.mark.anyio]

REPO: Final = Path(__file__).resolve().parents[1]
CORE: Final = importlib.metadata.version("spectrafit-core")
LOCK: Final = f'version = 1\n\n[[package]]\nname = "spectrafit-core"\nversion = "{CORE}"\n'
"""The smallest lockfile of this environment."""
UNKNOWN: Final = "sha256:" + "0" * 64
type Found = list[tuple[str, str, tuple[str, ...], str | None, str | None]]
"""Documents as the scan finds them: content id, type, parents, operation and its digest."""


type Keep = Callable[[str, tuple[str, ...], str | None], bool]
"""A condition on the type, the parents and the operation of a document."""


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture(autouse=True)
def _unbound(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(PROJECT_ENV, raising=False)


@pytest.fixture
def bound(tmp_path: Path) -> tuple[ProjectSession, Ids]:
    session, ids = _fresh_project(tmp_path, "project")
    (session.project.root / "uv.lock").write_text(LOCK)
    return session, ids


def members(session: ProjectSession, name: str) -> tuple[str, ...]:
    """Read a collection as another process does.

    Returns:
        tuple[str, ...]: Its content ids.
    """
    return project_collections(again(session)).named(name).members


def rev(session: ProjectSession, source: str, window: int) -> str:
    """Commit a smoothed revision of a signal.

    Returns:
        str: Its content id, computed from its bytes by this test module's own hash.
    """
    return id_of_bytes(dump_envelope(smooth(session, source, window)))


def preview(session: ProjectSession, source: str, window: int) -> PreparedSignal:
    """Smooth a signal without a commit, so no line of the log records it.

    Returns:
        PreparedSignal: The signal.
    """
    step = Smooth(source=source, method=MovingAverage(window=window))
    return run_view_step(
        step, ReportedPreview[SmoothReport], project=session, door="notebook"
    ).signal


def fit(session: ProjectSession, source: str) -> str:
    """Fit a line to a signal and store the result.

    Returns:
        str: The content id of the stored result.
    """
    line = LinearBackground(
        id="line",
        slope=ParameterSpec(value=0.0, min=-10.0, max=10.0),
        intercept=ParameterSpec(value=0.0, min=-10.0, max=10.0),
    )
    made = sf.fit(source=source, model=FitModel(components=(line,)), project=session)
    target = session.operations.entries()[-1].result_ids[-1]
    assert made is not None
    sf.commit(target=target, project=session)
    return target


def relabelled(envelope: bytes) -> bytes:
    """Write another schema revision into an envelope, which leaves its content id as it is.

    Returns:
        bytes: The envelope with the next REVISION.
    """
    label = json.loads(envelope)["schema_version"]
    model, revision, addition = label.split("-")
    return envelope.replace(label.encode(), f"{model}-{int(revision) + 1}-{addition}".encode())


def folder_of(session: ProjectSession, name: str) -> Path:
    return session.project.root / "verification" / "snapshots" / name


def folder_bytes(folder: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in folder.iterdir()}


def _raised(error: OSError) -> None:
    raise error


def scan(
    session: ProjectSession, keep: Callable[[str, tuple[str, ...], str | None], bool]
) -> Found:
    """Open every object file with `json`, without the product's index or store.

    A folder that cannot be listed fails the scan: skipped, it would hide the same documents
    here as in a search that skips it. A kept step is no document of a search.

    Args:
        session (ProjectSession): The bound project.
        keep (Keep): Takes the type, the parents and
            the operation.

    Returns:
        Found: The documents kept, sorted by content id.
    """
    found: Found = []
    walk = os.walk(session.store.root, onerror=_raised)
    files = [Path(folder, name) for folder, _, names in walk for name in names]
    for path in files:
        if path.suffix != ".json":
            continue
        data = path.read_bytes()
        envelope = json.loads(data)
        if envelope["doc_type"] == "step":
            continue
        body = envelope["body"]
        parents = tuple(body.get("parents", ()))
        operation = body["operation"]["name"] if "operation" in body else None
        digest = body["operation"]["digest"] if "operation" in body else None
        if keep(envelope["doc_type"], parents, operation):
            found.append((id_of_bytes(data), envelope["doc_type"], parents, operation, digest))
    return sorted(found)


def searched(search: document_index.DocumentSearch) -> Found:
    assert search.unreadable == ()
    return [
        (d.content_id, d.doc_type, d.parents, d.operation, d.plan_hash) for d in search.documents
    ]


def assert_search_is_the_scan(session: ProjectSession, state: str) -> None:
    """Compare every kind of search with the scan and check the state the index was found in."""
    everything = scan(session, lambda _type, _parents, _operation: True)
    parents = {parent for _, _, above, _, _ in everything for parent in above}
    for doc_type in ("raw_signal", "prepared_signal", "modelled_result", "absent"):
        found = find_documents(session, doc_type=doc_type)
        assert searched(found) == scan(session, lambda t, _p, _o, want=doc_type: t == want)
        assert found.index == state
    for parent in (*parents, UNKNOWN):
        found = find_documents(session, parent=parent)
        assert searched(found) == scan(session, lambda _t, p, _o, want=parent: want in p)
    for operation in ("smooth", "combine", "fit", "absent"):
        found = find_documents(session, operation=operation)
        assert searched(found) == scan(session, lambda _t, _p, o, want=operation: o == want)
    assert searched(find_documents(session)) == everything


# collections


def test_a_new_revision_leaves_a_collection_alone_until_its_member_is_moved(
    bound: tuple[ProjectSession, Ids],
) -> None:
    """Two new revisions of a member, then one explicit move to the second of them."""
    session, ids = bound
    a, b, k = ids["a"], ids["b"], ids["k"]
    first = rev(session, a, 3)
    sf.new_collection(name="fig-2", members=(b, first, k), project=session)
    assert members(session, "fig-2") == (b, first, k)

    second = rev(session, a, 5)
    third = rev(session, first, 3)
    assert len({first, second, third}) == 3
    assert members(session, "fig-2") == (b, first, k)
    sf.commit(target=second, project=session)
    sf.commit(target=third, project=session)
    assert session.store.contains(third)
    assert members(session, "fig-2") == (b, first, k)

    moved = sf.move_member(collection="fig-2", member=first, to=third, project=session)
    assert moved.members == (b, third, k)
    assert members(session, "fig-2") == (b, third, k)
    fourth = rev(session, third, 3)
    assert fourth != third
    assert members(session, "fig-2") == (b, third, k)


def test_collecting_again_replaces_the_list_and_the_log_keeps_both(
    bound: tuple[ProjectSession, Ids],
) -> None:
    session, ids = bound
    sf.new_collection(name="one", members=(ids["a"],), project=session)
    sf.new_collection(name="two", members=(ids["k"],), project=session)
    sf.new_collection(name="one", members=(ids["b"], ids["a"]), project=session)
    listed = sf.list_collections(project=session)
    assert [(c.name, c.members) for c in listed.collections] == [
        ("one", (ids["b"], ids["a"])),
        ("two", (ids["k"],)),
    ]
    assert listed.unread_lines == ()
    assert [line.kind for line in session.operations.entries()] == ["new_collection"] * 3


def test_a_refused_change_of_a_collection_records_nothing(
    bound: tuple[ProjectSession, Ids],
) -> None:
    session, ids = bound
    a, b, k = ids["a"], ids["b"], ids["k"]
    first = rev(session, a, 3)
    sf.new_collection(name="c", members=(a, b), project=session)
    before = session.operations.path.read_bytes()
    with pytest.raises(CollectionError, match="neither stored in the project nor made by"):
        sf.new_collection(name="c", members=(a, UNKNOWN), project=session)
    with pytest.raises(CollectionError, match="no collection 'd'"):
        sf.move_member(collection="d", member=a, to=first, project=session)
    with pytest.raises(CollectionError, match="is no member of the collection 'c'"):
        sf.move_member(collection="c", member=k, to=first, project=session)
    with pytest.raises(CollectionError, match="is already a member of the collection 'c'"):
        sf.move_member(collection="c", member=a, to=b, project=session)
    with pytest.raises(CollectionError, match="is no revision of the dataset of"):
        sf.move_member(collection="c", member=a, to=k, project=session)
    with pytest.raises(CollectionError, match="neither stored in the project nor made by"):
        sf.move_member(collection="c", member=a, to=UNKNOWN, project=session)
    assert session.operations.path.read_bytes() == before
    assert members(session, "c") == (a, b)


def test_the_product_of_a_preview_is_no_member(bound: tuple[ProjectSession, Ids]) -> None:
    """The session holds the previewed signal, but no other process could make it again."""
    session, ids = bound
    signal = preview(session, ids["a"], 7)
    with pytest.raises(CollectionError, match="made by a recorded step"):
        sf.new_collection(name="c", members=(id_of_bytes(dump_envelope(signal)),), project=session)


def test_a_kept_step_is_no_member(bound: tuple[ProjectSession, Ids]) -> None:
    """The store holds the step under its digest, but it is no document."""
    session, ids = bound
    step = session.plans.put(ExpressionCheckStep(expression="z"))
    assert session.store.contains(step)
    before = session.operations.entries()
    with pytest.raises(CollectionError, match="neither stored in the project nor made by"):
        sf.new_collection(name="c", members=(ids["a"], step), project=session)
    assert session.operations.entries() == before


def test_a_result_moves_only_to_another_result(bound: tuple[ProjectSession, Ids]) -> None:
    session, ids = bound
    of_a, of_b = fit(session, ids["a"]), fit(session, ids["b"])
    sf.new_collection(name="fits", members=(of_a,), project=session)
    with pytest.raises(CollectionError, match="is a raw_signal, not a modelled_result"):
        sf.move_member(collection="fits", member=of_a, to=ids["a"], project=session)
    sf.move_member(collection="fits", member=of_a, to=of_b, project=session)
    assert members(session, "fits") == (of_b,)


@pytest.mark.parametrize(
    ("name", "count", "valid"),
    [
        ("a", 1, True),
        ("a" * 64, MAX_MEMBERS, True),
        ("a" * 65, 1, False),
        ("", 1, False),
        ("../up", 1, False),
        ("-a", 1, False),
        ("a", 0, False),
        ("a", MAX_MEMBERS + 1, False),
    ],
)
def test_the_bounds_of_a_collection(name: str, count: int, *, valid: bool) -> None:
    ids = tuple(f"sha256:{number:064x}" for number in range(count))
    if valid:
        assert NewCollection(name=name, members=ids).members == ids
        return
    with pytest.raises(ValidationError):
        NewCollection(name=name, members=ids)


def test_a_document_is_named_once() -> None:
    with pytest.raises(ValidationError, match="is named twice"):
        NewCollection(name="c", members=(UNKNOWN, UNKNOWN))
    with pytest.raises(ValidationError, match="is named twice"):
        TakeSnapshot(name="s", revisions=(UNKNOWN, UNKNOWN))


def test_the_later_of_two_moves_at_the_same_moment_is_refused(
    bound: tuple[ProjectSession, Ids], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Another process moves the member after this one checked the move, before it records it."""
    session, ids = bound
    a = ids["a"]
    mine, other = rev(session, a, 3), rev(session, a, 5)
    sf.new_collection(name="c", members=(a,), project=session)
    append = OperationLog.append

    def late(  # noqa: PLR0913  # the signature of the method it stands for
        log: OperationLog,
        *,
        origin: Origin,
        step: Step,
        result_ids: tuple[str, ...],
        proposal_id: int | None,
        check: LogCheck | None,
    ) -> Operation:
        monkeypatch.setattr(OperationLog, "append", append)
        sf.move_member(collection="c", member=a, to=other, project=again(session))
        return append(
            log,
            origin=origin,
            step=step,
            result_ids=result_ids,
            proposal_id=proposal_id,
            check=check,
        )

    monkeypatch.setattr(OperationLog, "append", late)
    with pytest.raises(CollectionError, match="is no member of the collection 'c'"):
        sf.move_member(collection="c", member=a, to=mine, project=session)
    found = project_collections(again(session))
    assert found.named("c").members == (other,)
    assert found.unread_lines == ()


def test_a_member_moves_to_a_stored_revision_that_no_line_records(
    bound: tuple[ProjectSession, Ids],
) -> None:
    """Library code put it into the store; its own parents say which dataset it belongs to."""
    session, ids = bound
    child = preview(session, ids["a"], 3)
    session.store.put(child)
    to = id_of_bytes(dump_envelope(child))
    sf.new_collection(name="c", members=(ids["a"],), project=session)
    sf.move_member(collection="c", member=ids["a"], to=to, project=session)
    assert members(session, "c") == (to,)


def test_a_log_line_that_cannot_be_used_is_named_and_changes_nothing(
    bound: tuple[ProjectSession, Ids],
) -> None:
    """Two checkouts of a project whose logs were joined by hand leave such a line."""
    session, ids = bound
    a = ids["a"]
    first, second = rev(session, a, 3), rev(session, a, 5)
    sf.new_collection(name="c", members=(a,), project=session)
    for to in (first, second):
        session.operations.append(origin="human", step=MoveMember(collection="c", member=a, to=to))
    session.operations.append(
        origin="human", step=MoveMember(collection="gone", member=a, to=first)
    )
    found = project_collections(session)
    assert found.named("c").members == (first,)
    assert found.unread_lines == (5, 6)


class CollectionMachine(RuleBasedStateMachine):
    """Collections against a dictionary of lists, read back by a new session each time."""

    def __init__(self) -> None:
        """Make the folder of one run."""
        super().__init__()
        self.folder = Path(tempfile.mkdtemp())
        self.model: dict[str, list[str]] = {}

    @initialize()
    def start(self) -> None:
        """Make a project with the raw signals of the door tests."""
        self.session, ids = _fresh_project(self.folder, "project")
        self.ids = [ids["a"], ids["b"]]
        self.family = {ids["a"]: "a", ids["b"]: "b"}

    @rule(draw=st.data(), name=st.sampled_from(["x", "y"]))
    def collect(self, draw: st.DataObject, name: str) -> None:
        """Name any list of the ids made so far."""
        chosen = draw.draw(st.lists(st.sampled_from(self.ids), min_size=1, unique=True))
        sf.new_collection(name=name, members=tuple(chosen), project=self.session)
        self.model[name] = chosen

    @rule(draw=st.data(), window=st.sampled_from([3, 5]))
    def revise(self, draw: st.DataObject, window: int) -> None:
        """Commit a new revision of any signal."""
        source = draw.draw(st.sampled_from(self.ids))
        made = rev(self.session, source, window)
        if made not in self.ids:
            self.ids.append(made)
            self.family[made] = self.family[source]

    @precondition(lambda self: self.model)
    @rule(draw=st.data())
    def move(self, draw: st.DataObject) -> None:
        """Move a member to any id; only one of its dataset that is no member is taken."""
        name = draw.draw(st.sampled_from(sorted(self.model)))
        held = self.model[name]
        member, to = draw.draw(st.sampled_from(held)), draw.draw(st.sampled_from(self.ids))
        allowed = to not in held and self.family[to] == self.family[member]
        try:
            sf.move_member(collection=name, member=member, to=to, project=self.session)
        except CollectionError:
            assert not allowed
        else:
            assert allowed
            held[held.index(member)] = to

    @invariant()
    def same(self) -> None:
        """Compare with the oracle."""
        if not hasattr(self, "session"):
            return
        found = project_collections(again(self.session))
        assert {c.name: list(c.members) for c in found.collections} == self.model
        assert found.unread_lines == ()

    @override
    def teardown(self) -> None:
        shutil.rmtree(self.folder)


TestCollectionMachine = CollectionMachine.TestCase
TestCollectionMachine.settings = settings(max_examples=12, stateful_step_count=8, deadline=None)


# snapshots


def test_a_snapshot_keeps_its_ids_and_bytes_whatever_the_project_does_later(
    bound: tuple[ProjectSession, Ids],
) -> None:
    """A raw signal, a signal only the log records and a stored result, frozen by collection."""
    session, ids = bound
    prepared = smooth(session, ids["a"], 3)
    first = id_of_bytes(dump_envelope(prepared))
    result = fit(session, ids["b"])
    assert not session.store.contains(first)
    expected = {
        ids["k"]: session.store.object_path(ids["k"]).read_bytes(),
        first: dump_envelope(prepared),
        result: session.store.object_path(result).read_bytes(),
    }
    sf.new_collection(name="fig-2", members=tuple(expected), project=session)
    sf.snapshot(name="submitted", collection="fig-2", project=session)
    folder = folder_of(session, "submitted")
    written = folder_bytes(folder)

    def assert_frozen() -> None:
        other = again(session)
        manifest = sf.show_snapshot(name="submitted", project=other).manifest
        assert [r.content_id for r in manifest.revisions] == list(expected)
        for revision in manifest.revisions:
            frozen = read_frozen(other, "submitted", revision.content_id)
            assert frozen == expected[revision.content_id]
            assert id_of_bytes(frozen) == revision.content_id
            assert revision.sha256 == "sha256:" + hashlib.sha256(frozen).hexdigest()
        assert folder_bytes(folder) == written

    assert_frozen()
    second = rev(session, first, 5)
    sf.move_member(collection="fig-2", member=first, to=second, project=session)
    sf.commit(target=second, project=session)
    fit(session, ids["a"])
    assert_frozen()
    sf.snapshot(name="revised", collection="fig-2", project=session)
    revised = read_snapshot(session, "revised").manifest
    assert [r.content_id for r in revised.revisions] == [ids["k"], second, result]
    sf.new_collection(name="fig-2", members=(ids["a"],), project=session)
    assert_frozen()
    live = session.store.object_path(ids["k"])
    stored = live.read_bytes()
    live.write_bytes(stored.replace(b'"ps"', b'"pz"', 1))
    assert live.read_bytes() != stored
    assert_frozen()
    live.write_bytes(relabelled(stored))
    assert id_of_bytes(live.read_bytes()) == ids["k"]
    assert session.store.envelope(ids["k"]) != expected[ids["k"]]
    assert_frozen()
    shutil.rmtree(session.store.root)
    session.store.root.mkdir()
    assert_frozen()


def test_a_snapshot_that_could_not_be_read_back_is_not_taken(
    bound: tuple[ProjectSession, Ids], monkeypatch: pytest.MonkeyPatch
) -> None:
    session, ids = bound
    revisions = (ids["a"], ids["k"])
    sf.snapshot(name="s", revisions=revisions, project=session)
    size = (folder_of(session, "s") / "revisions.jsonl").stat().st_size
    monkeypatch.setattr(snapshots, "MAX_OBJECT_BYTES", size - 1)
    with pytest.raises(SnapshotError, match=f"take more than {size - 1} bytes"):
        sf.snapshot(name="t", revisions=revisions, project=session)
    assert not folder_of(session, "t").exists()


def test_a_snapshot_is_never_overwritten(bound: tuple[ProjectSession, Ids]) -> None:
    session, ids = bound
    sf.snapshot(name="s", revisions=(ids["a"],), project=session)
    before = folder_bytes(folder_of(session, "s"))
    with pytest.raises(SnapshotError, match="already took a snapshot 's'"):
        sf.snapshot(name="s", revisions=(ids["b"],), project=session)
    assert folder_bytes(folder_of(session, "s")) == before
    shutil.rmtree(folder_of(session, "s"))  # its name never stands for other documents
    with pytest.raises(SnapshotError, match="already took a snapshot 's'"):
        sf.snapshot(name="s", revisions=(ids["b"],), project=session)
    folder_of(session, "t").mkdir(parents=True)
    (folder_of(session, "t") / "uv.lock").write_text("mine")
    with pytest.raises(SpectraFitError, match="already exists and is never overwritten"):
        sf.snapshot(name="t", revisions=(ids["b"],), project=session)
    assert folder_bytes(folder_of(session, "t")) == {"uv.lock": b"mine"}


@pytest.mark.parametrize("name", sorted(snapshots._ROLES))  # noqa: SLF001  # one case per file
def test_one_changed_byte_in_any_file_of_a_snapshot_is_refused(
    bound: tuple[ProjectSession, Ids], name: str
) -> None:
    session, ids = bound
    sf.snapshot(name="s", revisions=(ids["a"], ids["k"]), project=session)
    path = folder_of(session, "s") / name
    data = path.read_bytes()
    path.write_bytes(data[:-2] + bytes([data[-2] ^ 1]) + data[-1:])
    with pytest.raises(SnapshotError, match=rf"\({name}\) has changed"):
        read_snapshot(session, "s")
    path.write_bytes(data)
    assert read_snapshot(session, "s").manifest.name == "s"


def test_a_snapshot_rewritten_to_fit_itself_is_refused(bound: tuple[ProjectSession, Ids]) -> None:
    """A folder whose digests all agree, but which is not the one the log recorded."""
    session, ids = bound
    sf.snapshot(name="s", revisions=(ids["a"],), project=session)
    sf.snapshot(name="t", revisions=(ids["b"],), project=session)
    forged = folder_bytes(folder_of(session, "t"))
    manifest = json.loads(forged["snapshot.json"])
    manifest["name"] = "s"
    forged["snapshot.json"] = json.dumps(manifest).encode()
    del forged["checksums.sha256"]
    forged["checksums.sha256"] = "".join(
        f"{hashlib.sha256(forged[n]).hexdigest()}  {n}\n" for n in sorted(forged)
    ).encode()
    snapshots.check_snapshot(forged)
    for name, data in forged.items():
        (folder_of(session, "s") / name).write_bytes(data)
    with pytest.raises(SnapshotError, match="has changed"):
        read_snapshot(session, "s")


def test_a_frozen_document_of_another_schema_revision_is_not_the_frozen_one(
    bound: tuple[ProjectSession, Ids],
) -> None:
    """A content id leaves out the schema revision, so only the digest of the bytes sees this."""
    session, ids = bound
    sf.snapshot(name="s", revisions=(ids["a"],), project=session)
    files = folder_bytes(folder_of(session, "s"))
    old = files["revisions.jsonl"]
    other = relabelled(old)
    assert id_of_bytes(other[:-1]) == ids["a"]
    files["revisions.jsonl"] = other
    del files["checksums.sha256"]
    files["checksums.sha256"] = "".join(
        f"{hashlib.sha256(files[n]).hexdigest()}  {n}\n" for n in sorted(files)
    ).encode()
    with pytest.raises(SnapshotError, match=r"frozen bytes of .* have changed"):
        snapshots.check_snapshot(files)


def test_the_checksum_list_covers_every_other_file(bound: tuple[ProjectSession, Ids]) -> None:
    """The form of ``sha256sum -c``: the digest, two blanks, the name."""
    session, ids = bound
    sf.snapshot(name="s", revisions=(ids["a"],), project=session)
    files = folder_bytes(folder_of(session, "s"))
    lines = files.pop("checksums.sha256").decode().splitlines()
    listed = {name: digest for digest, name in (line.split("  ") for line in lines)}
    assert listed == {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}


def test_what_cannot_be_frozen_is_refused_and_leaves_nothing(
    bound: tuple[ProjectSession, Ids],
) -> None:
    session, ids = bound
    line = LinearBackground(
        id="line", slope=ParameterSpec(value=0.0), intercept=ParameterSpec(value=0.0)
    )
    sf.fit(source=ids["a"], model=FitModel(components=(line,)), project=session)
    unstored = session.operations.entries()[-1].result_ids[-1]
    before = session.operations.path.read_bytes()
    with pytest.raises(SnapshotError, match="is a modelled_result that is not stored"):
        sf.snapshot(name="s", revisions=(unstored,), project=session)
    with pytest.raises(CollectionError, match="made by a recorded step"):
        sf.snapshot(name="s", revisions=(UNKNOWN,), project=session)
    with pytest.raises(CollectionError, match="no collection 'c'"):
        sf.snapshot(name="s", collection="c", project=session)
    with pytest.raises(SnapshotError, match="took no snapshot 's'"):
        sf.show_snapshot(name="s", project=session)
    assert session.operations.path.read_bytes() == before
    assert not (session.project.root / "verification").exists()


@pytest.mark.parametrize(("collection", "revisions"), [(None, ()), ("c", (UNKNOWN,))])
def test_a_snapshot_names_one_source(collection: str | None, revisions: tuple[str, ...]) -> None:
    with pytest.raises(ValidationError, match="give either a collection or the content ids"):
        TakeSnapshot(name="s", collection=collection, revisions=revisions)


def test_a_collection_changed_after_the_dry_run_refuses_the_snapshot(
    bound: tuple[ProjectSession, Ids],
) -> None:
    session, ids = bound
    sf.new_collection(name="c", members=(ids["a"],), project=session)
    step = TakeSnapshot(name="s", collection="c")
    dry = commit_step(step, approval=DryRun(), project=session, gate=None, door="library")
    assert dry.planned is not None
    sf.new_collection(name="c", members=(ids["b"],), project=session)
    approval = HumanApproval(preview_digest=dry.planned.preview_digest)
    with pytest.raises(PlanChangedError):
        commit_step(step, approval=approval, project=session, gate=None, door="library")
    assert not folder_of(session, "s").exists()


def test_a_frozen_document_is_read_only_by_an_id_of_the_snapshot(
    bound: tuple[ProjectSession, Ids],
) -> None:
    session, ids = bound
    sf.snapshot(name="s", revisions=(ids["a"],), project=session)
    with pytest.raises(SnapshotError, match="does not hold"):
        read_frozen(session, "s", ids["b"])


# the index


def test_a_search_equals_a_scan_of_every_stored_document_also_with_an_old_index(
    bound: tuple[ProjectSession, Ids],
) -> None:
    """Current, then older than the store after an added, a removed and a rewritten object."""
    session, ids = bound
    index = session.project.root / ".spectrafit" / "cache" / "index.json"
    assert_search_is_the_scan(session, "missing")
    first = rev(session, ids["a"], 3)
    sf.commit(target=first, project=session)
    again_smoothed = rev(session, first, 5)
    sf.commit(target=again_smoothed, project=session)
    result = fit(session, ids["b"])
    joined = sf.combine(
        source=ids["a"], other=ids["b"], operation="sum", ratio_floor=1e-9, project=session
    )
    sf.commit(target=joined.content_id, project=session)
    for parent in (ids["a"], ids["b"]):  # each of the two parents leads to it
        children = find_documents(session, parent=parent, operation="combine").documents
        assert [(d.content_id, d.parents) for d in children] == [
            (joined.content_id, (ids["a"], ids["b"]))
        ]
    assert index.is_file()
    assert_search_is_the_scan(session, "current")
    (made,) = find_documents(session, parent=first).documents
    assert (made.content_id, made.operation) == (again_smoothed, "smooth")
    (fitted,) = find_documents(session, doc_type="modelled_result").documents
    assert (fitted.content_id, fitted.parents) == (result, (ids["b"],))

    old = index.read_bytes()
    added = session.store.put(raw([0.0, 1.0], [2.0, 3.0]))
    assert added in {entry[0] for entry in scan(session, lambda _t, _p, _o: True)}
    assert_search_is_the_scan(session, "stale")
    assert index.read_bytes() == old  # a search is a view: it never writes
    refresh_index(session)
    assert_search_is_the_scan(session, "current")

    session.store.object_path(added).unlink()
    assert_search_is_the_scan(session, "stale")
    refresh_index(session)
    assert_search_is_the_scan(session, "current")
    assert added not in index.read_text()

    rewritten = session.store.object_path(ids["a"])
    rewritten.write_bytes(relabelled(rewritten.read_bytes()))  # the same files, one of them newer
    assert_search_is_the_scan(session, "stale")
    refresh_index(session)
    assert_search_is_the_scan(session, "current")


@pytest.mark.parametrize("damage", ["cut", "edited", "link", "format"])
def test_a_damaged_index_is_not_believed(bound: tuple[ProjectSession, Ids], damage: str) -> None:
    session, _ids = bound
    refresh_index(session)
    index = session.project.root / ".spectrafit" / "cache" / "index.json"
    data = index.read_text()
    match damage:
        case "cut":
            index.write_text(data[:-5])
        case "edited":  # still a valid index file that fits the store, with a wrong type in it
            index.write_text(data.replace("raw_signal", "modelled_result", 1))
        case "format":
            index.write_text(data.replace('"format":1', '"format":2'))
        case _:
            index.rename(index.with_name("elsewhere.json"))
            index.symlink_to("elsewhere.json")
    assert_search_is_the_scan(session, "damaged")
    refresh_index(session)
    assert not index.is_symlink()
    assert_search_is_the_scan(session, "current")


def test_an_object_changed_in_place_is_listed_as_unreadable(
    bound: tuple[ProjectSession, Ids],
) -> None:
    """On POSIX the change time gives it away, though size and modification time are kept."""
    session, ids = bound
    refresh_index(session)
    path = session.store.object_path(ids["a"])
    facts, data = path.stat(), path.read_bytes()
    path.write_bytes(data.replace(b'"eV"', b'"eW"', 1))
    assert path.stat().st_size == facts.st_size
    assert path.read_bytes() != data
    if sys.platform != "win32":
        os.utime(path, ns=(facts.st_atime_ns, facts.st_mtime_ns))
    found = find_documents(session)
    assert (found.index, found.unreadable) == ("stale", (ids["a"],))
    assert [d.content_id for d in found.documents] == sorted(set(ids.values()) - {ids["a"]})
    path.write_bytes(data)
    assert find_documents(session).unreadable == ()


def test_an_object_that_could_not_be_read_once_is_read_again(
    bound: tuple[ProjectSession, Ids], monkeypatch: pytest.MonkeyPatch
) -> None:
    session, ids = bound

    def fail(_store: ObjectStore, _content_id: str) -> bytes:
        problem = "temporary read failure"
        raise StoreError(problem, "retry")

    with monkeypatch.context() as patch:
        patch.setattr(ObjectStore, "envelope", fail)
        refresh_index(session)
        assert find_documents(session).unreadable == tuple(sorted(ids.values()))
    assert_search_is_the_scan(session, "stale")
    refresh_index(session)
    assert_search_is_the_scan(session, "current")


def test_a_document_of_a_newer_version_is_found_and_frozen(
    bound: tuple[ProjectSession, Ids],
) -> None:
    """The store keeps a field this release does not know; so do the index and a snapshot."""
    session, ids = bound
    signal = preview(session, ids["a"], 3)
    version = signal.SCHEMA_VERSION
    newer = version.model_copy(update={"addition": version.addition + 1})
    data = dump_envelope(signal, {"/operation/note": "extra"}, newer)
    content_id = id_of_bytes(data)
    path = session.store.object_path(content_id)
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(data)
    assert session.store.get_any(content_id, REGISTRY).content_id == content_id
    assert_search_is_the_scan(session, "missing")
    sf.snapshot(name="s", revisions=(content_id,), project=session)
    assert read_frozen(session, "s", content_id) == data


@pytest.mark.skipif(sys.platform == "win32", reason="a named pipe is a POSIX file")
def test_an_index_that_is_no_regular_file_is_never_opened(
    bound: tuple[ProjectSession, Ids], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A read of a named pipe would wait for ever, after the commit was recorded."""
    session, _ids = bound
    index = session.project.root / ".spectrafit" / "cache" / "index.json"
    os.mkfifo(index)
    read = document_index.read_capped

    def guarded(path: Path, limit: int) -> bytes:
        assert path != index
        return read(path, limit)

    with monkeypatch.context() as patch:
        patch.setattr(document_index, "read_capped", guarded)
        assert_search_is_the_scan(session, "damaged")
        refresh_index(session)
    assert_search_is_the_scan(session, "current")


def test_only_a_changed_object_is_read_again(
    bound: tuple[ProjectSession, Ids], monkeypatch: pytest.MonkeyPatch
) -> None:
    session, _ids = bound
    refresh_index(session)
    added = session.store.put(raw([0.0, 1.0], [2.0, 3.0]))
    opened: list[str] = []
    read = document_index.record_of

    def spy(content_id: str, envelope: bytes) -> document_index.DocumentRecord:
        opened.append(content_id)
        return read(content_id, envelope)

    monkeypatch.setattr(document_index, "record_of", spy)
    assert len(find_documents(session).documents) == len(SIGNALS) + 1
    assert opened == [added]


def test_a_file_that_is_no_object_is_not_in_the_index(bound: tuple[ProjectSession, Ids]) -> None:
    """A half-written file, a note, and an object in a folder where the store never looks."""
    session, ids = bound
    path = session.store.object_path(ids["a"])
    shutil.copy(path, path.with_name(".half.tmp"))
    shutil.copy(path, path.with_name("note.json"))
    assert {d.content_id for d in find_documents(session).documents} == set(ids.values())
    other = session.store.root / "objects" / "zz"
    other.mkdir()
    path.rename(other / path.name)
    assert not session.store.contains(ids["a"])
    found = find_documents(session)
    assert {d.content_id for d in found.documents} == set(ids.values()) - {ids["a"]}
    assert found.unreadable == ()


def test_a_kept_step_is_no_document_of_a_search_also_when_it_is_cut_off(
    bound: tuple[ProjectSession, Ids],
) -> None:
    """The index knows a step, so a step out of reach is never a match that may be missing."""
    session, ids = bound
    step = session.plans.put(ExpressionCheckStep(expression="z"))
    for found in (find_documents(session), find_documents(session, doc_type="step")):
        assert step not in {document.content_id for document in found.documents}
        assert found.unreadable == ()
    refresh_index(session)
    assert find_documents(session).index == "current"
    path = session.store.object_path(step)
    path.unlink()
    path.mkdir()
    found = find_documents(session)
    assert {document.content_id for document in found.documents} == set(ids.values())
    assert found.unreadable == ()


def test_the_conditions_of_a_search_are_joined_by_and(bound: tuple[ProjectSession, Ids]) -> None:
    session, ids = bound
    of_a, of_b = fit(session, ids["a"]), fit(session, ids["b"])
    sf.commit(target=rev(session, ids["a"], 3), project=session)
    found = sf.find_documents(
        doc_type="modelled_result", parent=ids["a"], operation="fit", project=session
    )
    assert [d.content_id for d in found.documents] == [of_a]
    assert {d.content_id for d in find_documents(session, operation="fit").documents} == {
        of_a,
        of_b,
    }


def test_an_index_that_cannot_be_written_does_not_undo_a_commit(
    bound: tuple[ProjectSession, Ids], caplog: pytest.LogCaptureFixture
) -> None:
    session, ids = bound
    cache = session.project.root / ".spectrafit" / "cache"
    cache.rmdir()
    cache.write_text("a file")
    target = rev(session, ids["a"], 3)
    sf.commit(target=target, project=session)
    assert session.store.contains(target)
    assert "the index was not written" in caplog.text


def test_a_folder_that_cannot_be_listed_refuses_the_search_and_keeps_the_index(
    bound: tuple[ProjectSession, Ids],
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A link that leads to itself stands for a private folder: not even root can list it.

    A commit that stores a document meanwhile is kept, and does not write an index without the
    documents of that folder.
    """
    session, ids = bound
    refresh_index(session)
    index = session.project.root / ".spectrafit" / "cache" / "index.json"
    before = index.read_bytes()
    shard = session.store.object_path(ids["a"]).parent
    away = session.project.root / "away"
    shard.rename(away)
    shard.symlink_to(shard.name)
    target = rev(session, ids["b"], 3)
    sf.commit(target=target, project=session)
    assert session.store.contains(target)
    assert "the index was not written" in caplog.text
    assert index.read_bytes() == before
    with pytest.raises(StoreError, match=f"the object folder {shard.name} cannot be read"):
        find_documents(session)
    arguments = ["project", "find-documents", "--project", str(session.project.root), "--json"]
    assert run_cli(app, arguments) == codes.SETUP
    assert f"{shard.name}' is a symbolic link" in capsys.readouterr().err

    shard.unlink()
    away.rename(shard)
    assert_search_is_the_scan(session, "stale")
    refresh_index(session)
    assert_search_is_the_scan(session, "current")


def test_what_cannot_be_looked_at_refuses_the_search(bound: tuple[ProjectSession, Ids]) -> None:
    """The folder of all objects, and one file of a folder that can be listed."""
    session, ids = bound
    path = session.store.object_path(ids["a"])
    away = path.with_name("away")
    path.rename(away)
    path.symlink_to(path.name)
    with pytest.raises(StoreError, match=f"the object folder {path.parent.name} cannot be read"):
        find_documents(session)
    path.unlink()
    away.rename(path)
    assert_search_is_the_scan(session, "missing")
    objects = session.store.root / "objects"
    objects.rename(objects.with_name("away"))
    objects.symlink_to(objects.name)
    with pytest.raises(StoreError, match="the object folder objects cannot be read"):
        find_documents(session)


@pytest.mark.skipif(
    sys.platform == "win32" or os.geteuid() == 0,
    reason="a mode keeps only a non-root POSIX user out; the tests with a link pin the refusal",
)
@pytest.mark.parametrize("mode", [0o000, 0o111, 0o444])
@pytest.mark.parametrize("whole", [False, True])
def test_a_private_folder_refuses_the_search(
    bound: tuple[ProjectSession, Ids], mode: int, *, whole: bool
) -> None:
    """Closed, open by name only, and listed without access to its files."""
    session, ids = bound
    refresh_index(session)
    shard = session.store.object_path(ids["a"]).parent
    folder = shard.parent if whole else shard
    folder.chmod(mode)
    try:
        with pytest.raises(StoreError, match="cannot be read"):
            find_documents(session)
    finally:
        folder.chmod(0o755)
    assert_search_is_the_scan(session, "current")


def test_only_a_folder_of_the_store_can_refuse_a_search(
    bound: tuple[ProjectSession, Ids],
) -> None:
    """A file in place of a folder and a folder the store never looks in hide no document."""
    session, ids = bound
    objects = session.store.root / "objects"
    (objects / "other").symlink_to("other")
    free = next(f"{n:02x}" for n in range(256) if not (objects / f"{n:02x}").exists())
    (objects / free).write_text("no folder")
    assert {d.content_id for d in find_documents(session).documents} == set(ids.values())
    shutil.rmtree(objects)
    found = find_documents(session)
    assert (found.documents, found.unreadable) == ((), ())


def _cut_off(session: ProjectSession, place: str, damage: str) -> Callable[[], None]:
    """Put something the store cannot read in place of the folder or file of object ``a``.

    A link into a folder that is not there stands for a drive that is not mounted.

    Args:
        session (ProjectSession): The project.
        place (str): ``store``, ``objects``, ``folder`` or ``file``.
        damage (str): ``file``, ``link`` or ``folder``: what takes its place.

    Returns:
        Callable[[], None]: Puts the original back.
    """
    path = session.store.object_path(session.store.put(SIGNALS["a"]))
    target = {
        "store": path.parent.parent.parent,
        "objects": path.parent.parent,
        "folder": path.parent,
        "file": path,
    }[place]
    away = session.project.root / "away"
    target.rename(away)
    match damage:
        case "file":
            target.write_text("no folder")
        case "link":
            target.symlink_to(session.project.root / "unmounted" / target.name)
        case _:
            target.mkdir()

    def restore() -> None:
        if target.is_dir() and not target.is_symlink():
            target.rmdir()
        else:
            target.unlink()
        away.rename(target)

    return restore


def _indexed(session: ProjectSession) -> set[str]:
    """Read the content ids of the documents the index file holds, with `json` alone.

    Returns:
        set[str]: The ids, those of kept steps left out.
    """
    index = session.project.root / ".spectrafit" / "cache" / "index.json"
    entries = json.loads(index.read_bytes())["entries"]
    steps = set(session.plans.digests())
    return {entry["content_id"] for entry in entries} - steps


CUT_OFF: Final = [
    ("folder", "file"),
    ("folder", "link"),
    ("file", "link"),
    ("file", "folder"),
    ("objects", "file"),
    ("objects", "link"),
    ("store", "link"),
]
"""Where something takes the place of a folder or file of the store, and what does."""


@pytest.mark.parametrize(("place", "damage"), CUT_OFF)
def test_a_document_the_store_can_no_longer_reach_is_named_and_kept_by_a_commit(
    bound: tuple[ProjectSession, Ids], place: str, damage: str
) -> None:
    """The index knew it; a search names it as unreadable, a commit keeps it in the index."""
    session, ids = bound
    refresh_index(session)
    known = _indexed(session)
    assert known == set(ids.values())
    shard = ids["a"][7:9]
    hidden = {
        "store": known,
        "objects": known,
        "folder": {i for i in known if i[7:9] == shard},
        "file": {ids["a"]},
    }[place]
    restore = _cut_off(session, place, damage)
    found = find_documents(session)
    assert found.unreadable == tuple(sorted(hidden))
    assert {d.content_id for d in found.documents} == known - hidden
    assert found.index == "current"
    added = set[str]()
    if place not in {"store", "objects"}:
        added.add(rev(session, ids["b"], 3))
        sf.commit(target=next(iter(added)), project=session)
        assert next(iter(added))[7:9] != shard
    else:
        refresh_index(session)
    assert _indexed(session) == known | added
    found = find_documents(session)
    assert (found.unreadable, found.index) == (tuple(sorted(hidden)), "current")
    assert {d.content_id for d in found.documents} == (known | added) - hidden
    restore()
    assert_search_is_the_scan(session, "stale" if place == "file" else "current")


def test_a_store_folder_behind_a_link_that_leads_somewhere_is_read_through_it(
    bound: tuple[ProjectSession, Ids],
) -> None:
    """Only a link that leads nowhere cuts the store off; one to the moved store is followed."""
    session, ids = bound
    refresh_index(session)
    root = session.store.root
    away = session.project.root / "away"
    root.rename(away)
    root.symlink_to(away)
    found = find_documents(session)
    assert {d.content_id for d in found.documents} == set(ids.values())
    assert (found.unreadable, found.index) == ((), "current")
    root.unlink()
    (session.project.root / "empty").mkdir()
    root.symlink_to(session.project.root / "empty")
    found = find_documents(session)
    assert (found.documents, found.unreadable, found.index) == ((), (), "stale")


@pytest.mark.parametrize(("place", "damage"), CUT_OFF)
def test_without_an_index_only_an_object_file_cut_off_is_named(
    bound: tuple[ProjectSession, Ids], place: str, damage: str
) -> None:
    """Nothing tells which documents a folder that is not there held; a file names itself."""
    session, ids = bound
    _cut_off(session, place, damage)
    found = find_documents(session)
    assert found.unreadable == ((ids["a"],) if place == "file" else ())
    assert found.index == "missing"


class IndexMachine(RuleBasedStateMachine):
    """Objects come and go, the index is renewed or not; a search is always the scan."""

    def __init__(self) -> None:
        """Make the folder of one run."""
        super().__init__()
        self.folder = Path(tempfile.mkdtemp())

    @initialize()
    def start(self) -> None:
        """Make a project with the raw signals of the door tests."""
        self.session, _ids = _fresh_project(self.folder, "project")

    @rule(value=st.integers(0, 5))
    def add(self, value: int) -> None:
        """Store one of six signals."""
        self.session.store.put(raw([0.0, 1.0], [float(value), 1.0]))

    @rule(draw=st.data())
    def remove(self, draw: st.DataObject) -> None:
        """Delete any object file."""
        stored = sorted(self.session.store.root.rglob("*.json"))
        if stored:
            draw.draw(st.sampled_from(stored)).unlink()

    @rule()
    def renew(self) -> None:
        """Renew the index file."""
        refresh_index(self.session)
        assert find_documents(self.session).index == "current"

    @invariant()
    def same(self) -> None:
        """Compare with the oracle."""
        if hasattr(self, "session"):
            found = searched(find_documents(self.session))
            assert found == scan(self.session, lambda _t, _p, _o: True)

    @override
    def teardown(self) -> None:
        shutil.rmtree(self.folder)


TestIndexMachine = IndexMachine.TestCase
TestIndexMachine.settings = settings(max_examples=25, stateful_step_count=12, deadline=None)


# the provenance record and the lockfile


def test_a_snapshot_carries_provenance_and_lockfile_and_is_refused_without_either(
    bound: tuple[ProjectSession, Ids], monkeypatch: pytest.MonkeyPatch
) -> None:
    session, ids = bound
    lock = (REPO / "uv.lock").read_bytes()
    (session.project.root / "uv.lock").write_bytes(lock)
    first = rev(session, ids["a"], 3)
    sf.snapshot(name="s", revisions=(ids["a"], first), project=session)
    folder = folder_of(session, "s")
    assert (folder / "uv.lock").read_bytes() == lock
    found = read_snapshot(session, "s")
    assert found.manifest.lockfile_sha256 == "sha256:" + hashlib.sha256(lock).hexdigest()
    record = json.loads((folder / "provenance.json").read_bytes())
    versions = {
        name.replace("-", "_"): importlib.metadata.version(name)
        for name in ("spectrafit", "spectrafit-core", "numpy", "pydantic")
    }
    line = session.operations.entries()[0]
    assert record == {
        "format": 1,
        "python": platform.python_version(),
        "platform": platform.platform(),
        **versions,
        "epoch": NUMERICS_EPOCH,
        "documents": [
            {
                "content_id": ids["a"],
                "doc_type": "raw_signal",
                "parents": [],
                "operation": None,
                "plan_hash": None,
            },
            {
                "content_id": first,
                "doc_type": "prepared_signal",
                "parents": [ids["a"]],
                "operation": "smooth",
                "plan_hash": line.plan_hash,
            },
        ],
    }

    for name, role in (("provenance.json", "provenance record"), ("uv.lock", "lockfile")):
        data = (folder / name).read_bytes()
        (folder / name).unlink()
        with pytest.raises(SnapshotError, match=f"has no {role} any more"):
            read_snapshot(session, "s")
        (folder / name).write_bytes(data)
    assert read_snapshot(session, "s") == found

    before = session.operations.path.read_bytes()
    (session.project.root / "uv.lock").unlink()
    with pytest.raises(SpectraFitError, match="the path in lockfile does not name a file"):
        sf.snapshot(name="without-lock", revisions=(ids["a"],), project=session)
    (session.project.root / "uv.lock").write_bytes(lock)

    def unknown(name: str) -> str:
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(snapshots.importlib.metadata, "version", unknown)
    with pytest.raises(SnapshotError, match="provenance record cannot name the version"):
        sf.snapshot(name="without-provenance", revisions=(ids["a"],), project=session)
    assert session.operations.path.read_bytes() == before
    assert sorted(p.name for p in folder.parent.iterdir()) == ["s"]


@pytest.mark.parametrize("name", sorted(snapshots._ROLES))  # noqa: SLF001  # one case per file
def test_files_without_one_of_the_five_are_no_snapshot(
    bound: tuple[ProjectSession, Ids], name: str
) -> None:
    session, ids = bound
    sf.snapshot(name="s", revisions=(ids["a"],), project=session)
    files = folder_bytes(folder_of(session, "s"))
    assert len(files) == 5
    del files[name]
    with pytest.raises(SnapshotError, match="the snapshot has no "):
        snapshots.check_snapshot(files)


def test_a_provenance_record_of_other_documents_is_refused(
    bound: tuple[ProjectSession, Ids],
) -> None:
    """Every digest fits; only the record describes another document than the frozen one."""
    session, ids = bound
    for name in ("a", "b"):
        sf.snapshot(name=name, revisions=(ids[name],), project=session)
    files = folder_bytes(folder_of(session, "a"))
    files["provenance.json"] = folder_bytes(folder_of(session, "b"))["provenance.json"]
    manifest = json.loads(files["snapshot.json"])
    manifest["provenance_sha256"] = "sha256:" + hashlib.sha256(files["provenance.json"]).hexdigest()
    files["snapshot.json"] = json.dumps(manifest).encode()
    del files["checksums.sha256"]
    files["checksums.sha256"] = "".join(
        f"{hashlib.sha256(files[name]).hexdigest()}  {name}\n" for name in sorted(files)
    ).encode()
    with pytest.raises(SnapshotError, match="does not describe the frozen documents"):
        snapshots.check_snapshot(files)


@pytest.mark.parametrize("field", ["provenance_sha256", "lockfile_sha256"])
def test_a_manifest_without_either_digest_is_refused(
    bound: tuple[ProjectSession, Ids], field: str
) -> None:
    session, ids = bound
    sf.snapshot(name="s", revisions=(ids["a"],), project=session)
    files = folder_bytes(folder_of(session, "s"))
    manifest = json.loads(files["snapshot.json"])
    del manifest[field]
    files["snapshot.json"] = json.dumps(manifest).encode()
    with pytest.raises(SnapshotError, match="malformed"):
        snapshots.check_snapshot(files)


@pytest.fixture
def no_collection() -> Iterator[None]:
    """Keep the garbage collector out of a test that runs into the recursion limit.

    A collection at the limit calls the collector callback of Hypothesis and the audit hook of
    `tests/conftest.py`, which fail there too. Python reports that on standard error, and the test
    turns red for its output, depending only on when the collection starts.

    Yields:
        None: While automatic collection is off.
    """
    gc.disable()
    try:
        yield
    finally:
        gc.enable()


@pytest.mark.usefixtures("no_collection")
@pytest.mark.parametrize(
    ("lock", "message"),
    [
        (b"", "no uv.lock file"),
        (b"\xff", "no uv.lock file"),
        (b"not toml", "no uv.lock file"),
        (LOCK.replace("version = 1", "version = 0", 1).encode(), "no uv.lock file"),
        (b"version = 1\n", "no uv.lock file"),
        (LOCK.replace("version = 1\n", "").encode(), "no uv.lock file"),
        (b"a = " + b"[" * 5000, "no uv.lock file"),
        (LOCK.replace("spectrafit-core", "numpy").encode(), "pins nothing for spectrafit-core"),
        (LOCK.replace(CORE, "0.0.1").encode(), r"pins 0\.0\.1 for spectrafit-core"),
        (
            f'{LOCK}[[package]]\nname = "spectrafit-core"\nversion = "0.0.1"\n'.encode(),
            re.escape(f"pins 0.0.1, {CORE} for spectrafit-core"),
        ),
        (b'version = 1\n[[package]]\nname = "spectrafit-core"\n', "pins None"),
        *(
            (f'{LOCK}[[package]]\nname = "{name}"\nversion = "0.0.1"\n'.encode(), f"1 for {name} ")
            for name in ("spectrafit", "numpy", "pydantic")
        ),
    ],
)
def test_a_lockfile_of_no_or_another_environment_is_refused(
    bound: tuple[ProjectSession, Ids], lock: bytes, message: str
) -> None:
    session, ids = bound
    (session.project.root / "uv.lock").write_bytes(lock)
    step = TakeSnapshot(name="s", revisions=(ids["a"],))
    with pytest.raises(SnapshotError, match=message):
        commit_step(step, approval=DryRun(), project=session, gate=None, door="library")
    with pytest.raises(SnapshotError, match=message):
        sf.snapshot(name="s", revisions=(ids["a"],), project=session)
    assert not (session.project.root / "verification").exists()


def test_a_lockfile_may_pin_a_package_twice_or_without_a_version(
    bound: tuple[ProjectSession, Ids],
) -> None:
    """`uv` locks one version per platform, and none for a package that computes its own."""
    session, ids = bound
    numpy = importlib.metadata.version("numpy")
    lock = LOCK + "".join(
        f'[[package]]\nname = "{name}"\n{version}\n'
        for name, version in (
            ("numpy", 'version = "0.0.1"'),
            ("numpy", f'version = "{numpy}"'),
            ("spectrafit", ""),
        )
    )
    (session.project.root / "uv.lock").write_text(lock)
    sf.snapshot(name="s", revisions=(ids["a"],), project=session)
    assert read_snapshot(session, "s").provenance.numpy == numpy


# every door


async def test_the_cli_and_an_agent_collect_move_and_freeze_like_the_notebook(
    bound: tuple[ProjectSession, Ids], capsys: pytest.CaptureFixture[str]
) -> None:
    """The CLI collects and freezes, an agent moves the member, the notebook reads it all."""
    session, ids = bound
    first = rev(session, ids["a"], 3)
    root = str(session.project.root)

    def run(*args: str) -> dict[str, JsonValue]:
        assert run_cli(app, ["project", *args, "--project", root, "--json"]) == 0
        return TypeAdapter(dict[str, JsonValue]).validate_json(capsys.readouterr().out)

    run("new-collection", "--name", "c", "--members", json.dumps([ids["a"]]), "--yes")
    step: dict[str, JsonValue] = {"collection": "c", "member": ids["a"], "to": first}
    file_tool_proposal(session, "project_move_member_commit", step)
    async with Client(
        build_server(project=again(session), gate=ApprovalGate(agent_commits=True))
    ) as client:
        dry = await client.call_tool("project_move_member_commit", {"step": step})
        assert dry.structured_content is not None
        token = dry.structured_content["confirm_token"]
        await client.call_tool("project_move_member_commit", {"step": step, "confirm_token": token})
        listed = await client.call_tool("project_list_collections", {"step": {}})
    assert listed.structured_content is not None
    assert listed.structured_content["collections"] == [{"name": "c", "members": [first]}]
    assert run("list-collections")["collections"] == [{"name": "c", "members": [first]}]

    lock = session.project.root / "uv.lock"
    lock.rename(lock.with_name("kept.lock"))
    arguments = ["project", "snapshot", "--name", "s", "--collection", '"c"', "--project", root]
    assert run_cli(app, [*arguments, "--yes"]) == codes.NOT_FOUND
    assert "uv.lock" in capsys.readouterr().err
    assert not folder_of(session, "s").exists()
    lock.with_name("kept.lock").rename(lock)
    run("snapshot", "--name", "s", "--collection", '"c"', "--yes")
    shown = run("show-snapshot", "--name", "s")
    assert shown == json.loads(read_snapshot(session, "s").model_dump_json())
    assert run("find-documents") == json.loads(find_documents(session).model_dump_json())


@pytest.mark.parametrize(
    "step",
    [
        NewCollection(name="c", members=(UNKNOWN,)),
        MoveMember(collection="c", member=UNKNOWN, to="sha256:" + "1" * 64),
        TakeSnapshot(name="s", collection="c"),
    ],
)
def test_without_a_project_every_step_is_refused(
    step: NewCollection | MoveMember | TakeSnapshot,
) -> None:
    with pytest.raises(ProjectBindingError, match="only in a bound project"):
        run_step(step, type(step).output_model, None)


def test_an_object_file_that_cannot_be_looked_at_names_its_folder_and_the_way_out(
    bound: tuple[ProjectSession, Ids], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A link leading nowhere is looked at once more; a refusal there says what to do."""
    session, ids = bound
    path = session.store.object_path(ids["a"])
    path.unlink()
    path.symlink_to(path.with_name("nowhere"))
    denied = PermissionError(errno.EACCES, "Permission denied")
    real = Path.lstat

    def lstat(self: Path) -> os.stat_result:
        if self == path:
            raise denied
        return real(self)

    monkeypatch.setattr(Path, "lstat", lstat)
    with pytest.raises(StoreError) as raised:
        find_documents(session)

    assert (raised.value.problem, raised.value.next_step) == (
        f"the object folder {path.parent.name} cannot be read ({describe(denied)})",
        "give yourself read access to the object store, then search again",
    )
