"""Verdict refs of merges and the garbage collection that walks ``origin.of``.

A committed merge gets exactly one ref under ``verdict/``. After a merge
committed without ``into``, a collection keeps that verdict and every object reachable through
the lineage of the merge, however deep, and deletes the one planted object nobody names. The
reachable set of a random DAG comes from scipy's graph search, not from the walk under test.
"""

import os
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.sparse import csr_array
from scipy.sparse.csgraph import breadth_first_order

import spectrafit as sf
from spectrafit.errors import StoreError
from spectrafit.prep.merge import Merge
from spectrafit.prep.smooth import MovingAverage, Smooth
from spectrafit.project import gc
from spectrafit.project.annotations import Annotation, AnnotationLog
from spectrafit.project.commit import CommitSetupError, commit_into, commit_result
from spectrafit.project.gc import GcPlan, collect, plan_gc
from spectrafit.project.hashing import ContentHash, content_hash
from spectrafit.project.identities import new_run_id
from spectrafit.project.ledger import RunEntry, RunLedger
from spectrafit.project.recipe import document_of
from spectrafit.project.refs import RefStore, head_name, verdict_name
from spectrafit.project.registry import REGISTRY
from spectrafit.project.session import init_project, open_project
from spectrafit.project.tiers import (
    MODELLED_RESULT_CHAIN,
    DerivedTable,
    ModelledResult,
    PreparedSignal,
    RawSignal,
    SourceFile,
)
from spectrafit.reading.columns import ColumnsOptions, TableFormat
from spectrafit.schema import Document, Registry, SchemaVer
from spectrafit.steps.paths import PathPolicy, ProjectPath

LONG_AGO = 1_000_000.0
"""A file time far in the past, so a planted object is older than any grace period."""


def _raw(scale: float) -> RawSignal:
    rng = np.random.default_rng(20261220)
    axis = np.linspace(7100.0, 7140.0, 161)
    values = scale * (2.0 * np.exp(-0.5 * ((axis - 7120.0) / 2.5) ** 2)) + rng.normal(0, 0.02, 161)
    return RawSignal(
        axis=axis.tolist(),
        values=values.tolist(),
        axis_unit="eV",
        value_unit="a.u.",
        source=SourceFile(path="raw/fe_k.dat", sha256="sha256:" + "ab" * 32),
    )


class _Rig:
    """A bound project and the steps run beside its session.

    The session itself holds no document, and a commit writes to a ledger outside the project,
    so only the refs and the records a test makes are roots.
    """

    def __init__(self, folder: Path) -> None:
        root = folder / "project"
        root.mkdir(parents=True)
        init_project(root)
        self.project = open_project(root, policy=PathPolicy.LOCATE)
        self.store = self.project.store
        self.refs = self.project.refs
        self.runs = self.project.runs
        self.operations = self.project.operations
        self.annotations = AnnotationLog(path=folder / "annotations.jsonl")
        self.workspace = self.project.workspace
        self.ledger = RunLedger(path=folder / "own-runs.jsonl")

    def read(self, raw: RawSignal) -> str:
        self.store.put(raw)
        self.workspace = self.workspace.with_document(raw)
        return content_hash(raw)

    def run(self, step: Smooth | Merge) -> PreparedSignal:
        self.workspace, output = self.workspace.run(step)
        made = document_of(output)
        assert isinstance(made, PreparedSignal)
        return made

    def smooth(self, source: str, window: int) -> PreparedSignal:
        return self.run(Smooth(source=source, method=MovingAverage(window=window)))

    def merge(self, *sources: str) -> PreparedSignal:
        return self.run(Merge(sources=sources, weighting="equal"))

    def commit(self, doc: PreparedSignal, *, into: str | None = None) -> RunEntry:
        if into is not None:
            return commit_into(into, doc, self.workspace, self.ledger)
        return commit_result(doc, self.workspace, self.ledger)

    def plan(
        self,
        *,
        grace_seconds: float = 0.0,
        now: float | None = None,
        extra_roots: tuple[str, ...] = (),
    ) -> GcPlan:
        """Plan the project with the annotation log of the rig, once it has one.

        Args:
            grace_seconds: As `plan_gc`.
            now: As `plan_gc`.
            extra_roots: As `plan_gc`.

        Returns:
            GcPlan: The plan.
        """
        return plan_gc(
            self.project,
            annotations=self.logs(),
            grace_seconds=grace_seconds,
            now=now,
            extra_roots=extra_roots,
        )

    def logs(self) -> tuple[AnnotationLog, ...]:
        return (self.annotations,) if self.annotations.path.exists() else ()

    def collect(self, plan: GcPlan) -> tuple[str, ...]:
        return collect(
            self.project, plan, annotations=self.logs(), grace_seconds=0.0, exclusive=True
        )


@pytest.fixture
def rig(tmp_path: Path) -> _Rig:
    return _Rig(tmp_path)


class _Diamond:
    """raw -> narrow, wide -> joined = merge(narrow, wide) -> final = merge(joined, narrow).

    Its lineage is these five documents and the four steps that made them, all of them objects.
    """

    def __init__(self, rig: _Rig) -> None:
        self.raw = rig.read(_raw(1.0))
        narrow = rig.smooth(self.raw, 5)
        wide = rig.smooth(self.raw, 7)
        self.narrow, self.wide = content_hash(narrow), content_hash(wide)
        joined = rig.merge(self.narrow, self.wide)
        self.joined = content_hash(joined)
        self.final_doc = rig.merge(self.joined, self.narrow)
        self.final = content_hash(self.final_doc)
        steps = {made.operation.digest for made in (narrow, wide, joined, self.final_doc)}
        self.lineage = {self.raw, self.narrow, self.wide, self.joined, self.final} | steps


def _plant(rig: _Rig, scale: float = 9.0) -> str:
    """Store one raw signal nothing names, with an old file time.

    Returns:
        str: Its content id.
    """
    planted = _raw(scale)
    content_id = rig.store.put(planted)
    os.utime(rig.store.object_path(content_id), (LONG_AGO, LONG_AGO))
    return content_id


def _verdicts(rig: _Rig) -> dict[str, str]:
    return {name: target for name, target in rig.refs.all().items() if name.startswith("verdict/")}


def test_every_committed_merge_gets_exactly_one_verdict_ref(rig: _Rig) -> None:
    """Merge outputs get one ref each; a repeat or a refused commit adds none."""
    diamond = _Diamond(rig)
    assert _verdicts(rig) == {}

    entry = rig.commit(diamond.final_doc)
    assert entry.stored
    expected = {
        verdict_name(diamond.joined): diamond.joined,
        verdict_name(diamond.final): diamond.final,
    }
    assert _verdicts(rig) == expected
    assert len(rig.refs.names("verdict")) == 2

    assert rig.commit(diamond.final_doc).stored
    assert _verdicts(rig) == expected

    tampered = PreparedSignal.model_validate(
        diamond.final_doc.model_copy(update={"values": [0.0] * 161}).model_dump()
    )
    assert not rig.commit(tampered).stored
    assert _verdicts(rig) == expected


def test_a_result_that_is_no_merge_gets_no_verdict_ref(rig: _Rig) -> None:
    raw = rig.read(_raw(1.0))
    smoothed = rig.smooth(raw, 5)
    assert rig.commit(smoothed).stored
    assert rig.refs.all() == {}


def test_a_verdict_ref_is_named_by_the_id_it_keeps() -> None:
    content_id = "sha256:" + "0123456789abcdef" * 4
    assert verdict_name(content_id) == "verdict/" + "0123456789abcdef" * 4
    with pytest.raises(StoreError, match="not a content id"):
        verdict_name("sha256:abc")


def test_into_names_the_committed_result_under_heads(rig: _Rig) -> None:
    diamond = _Diamond(rig)
    assert rig.commit(diamond.final_doc, into="best").stored
    assert rig.refs.get(head_name("best")) == diamond.final
    assert rig.refs.names("heads") == ("heads/best",)
    assert len(_verdicts(rig)) == 2


def test_into_needs_refs_and_a_valid_name(rig: _Rig) -> None:
    diamond = _Diamond(rig)
    with pytest.raises(StoreError, match="not a ref name"):
        rig.commit(diamond.final_doc, into="a/b")
    bare = rig.workspace.model_copy(update={"refs": None})
    with pytest.raises(CommitSetupError, match="needs the workspace's refs"):
        commit_into("best", diamond.final_doc, bare, rig.runs)
    assert rig.refs.all() == {}


def test_refs_round_trip_and_refuse_what_they_do_not_know(tmp_path: Path) -> None:
    refs = RefStore(root=tmp_path / "refs")
    assert refs.all() == {}
    first, second = "sha256:" + "11" * 32, "sha256:" + "22" * 32
    refs.set("heads/a", first)
    refs.set("heads/a", second)
    assert refs.get("heads/a") == second
    assert refs.get("heads/none") is None
    assert (tmp_path / "refs" / "heads" / "a").read_bytes() == f"{second}\n".encode()
    for bad in ("a", "Heads/a", "heads/.a", "heads/a/b", "heads/"):
        with pytest.raises(StoreError, match="not a ref name"):
            refs.set(bad, first)
    (tmp_path / "refs" / "heads" / "stray").write_text("not an id\n", encoding="ascii")
    with pytest.raises(StoreError, match="does not hold one content id"):
        refs.all()
    (tmp_path / "refs" / "heads" / "stray").unlink()
    (tmp_path / "refs" / "loose.txt").write_text(f"{first}\n", encoding="ascii")
    with pytest.raises(StoreError, match="not a ref"):
        refs.all()


def test_gc_after_a_merge_without_into_keeps_the_verdict_and_its_lineage_and_deletes_the_plant(
    rig: _Rig,
) -> None:
    """Only the verdict refs name anything; the lineage is 3 deep below the final merge."""
    diamond = _Diamond(rig)
    assert rig.commit(diamond.final_doc).stored
    planted = _plant(rig)
    before = set(rig.store.ids())
    assert before == diamond.lineage | {planted}
    verdict_file = rig.refs.root / verdict_name(diamond.final)
    verdict_bytes = verdict_file.read_bytes()

    plan = rig.plan()

    assert plan.delete == (planted,)
    assert set(plan.keep) == diamond.lineage
    assert set(rig.store.ids()) == before
    assert rig.collect(plan) == (planted,)
    assert set(rig.store.ids()) == diamond.lineage
    assert verdict_file.read_bytes() == verdict_bytes
    assert rig.refs.get(verdict_name(diamond.final)) == diamond.final
    assert not rig.store.contains(planted)
    assert rig.store.fetch(diamond.final, REGISTRY) is not None


def test_without_the_verdict_ref_the_same_lineage_is_garbage(rig: _Rig) -> None:
    """The mutant of dropping refs as roots: a lineage nothing names goes."""
    diamond = _Diamond(rig)
    assert rig.commit(diamond.final_doc).stored
    for name in rig.refs.names():
        (rig.refs.root / name).unlink()
    plan = rig.plan()
    assert set(plan.delete) == diamond.lineage
    assert plan.keep == ()


def test_the_final_verdict_alone_keeps_every_ancestor(rig: _Rig) -> None:
    diamond = _Diamond(rig)
    assert rig.commit(diamond.final_doc).stored
    (rig.refs.root / verdict_name(diamond.joined)).unlink()
    plan = rig.plan()
    assert plan.delete == ()
    assert set(plan.keep) == diamond.lineage


def test_a_head_given_with_into_keeps_the_result_without_its_verdict(rig: _Rig) -> None:
    diamond = _Diamond(rig)
    assert rig.commit(diamond.final_doc, into="best").stored
    for name in rig.refs.names("verdict"):
        (rig.refs.root / name).unlink()
    assert rig.plan().delete == ()


def _root_by_ref(rig: _Rig, target: str) -> None:
    rig.refs.set("heads/kept", target)


def _root_by_run(rig: _Rig, target: str) -> None:
    rig.runs.append(RunEntry(run_id=new_run_id(), status="stored", content_id=target))


def _root_by_operation(rig: _Rig, target: str) -> None:
    step = Smooth(source=target, method=MovingAverage(window=3))
    rig.operations.append(origin="human", step=step)


def _root_by_operation_result(rig: _Rig, target: str) -> None:
    other = "sha256:" + "ee" * 32
    step = Smooth(source=other, method=MovingAverage(window=3))
    rig.operations.append(origin="human", step=step, result_ids=(target,))


def _root_by_annotation(rig: _Rig, target: str) -> None:
    note = Annotation(target=target, author="a", created=datetime.now(UTC), text="keep")
    rig.annotations.append(note)


ROOTS: list[Callable[[_Rig, str], None]] = [
    _root_by_ref,
    _root_by_run,
    _root_by_operation,
    _root_by_operation_result,
    _root_by_annotation,
]


@pytest.mark.parametrize("name_it", ROOTS, ids=lambda fn: fn.__name__)
def test_whatever_a_ref_or_a_log_names_is_kept_and_the_rest_is_listed(
    rig: _Rig, name_it: Callable[[_Rig, str], None]
) -> None:
    """Each root kind keeps its object; a second plant nothing names is the whole delete list."""
    named, unnamed = _plant(rig, 3.0), _plant(rig, 4.0)
    assert set(rig.plan().delete) == {named, unnamed}
    name_it(rig, named)
    plan = rig.plan()
    assert plan.delete == (unnamed,)
    assert plan.keep == (named,)


def test_ids_a_caller_passes_as_extra_roots_are_kept(rig: _Rig) -> None:
    named = _plant(rig, 3.0)
    assert rig.plan(extra_roots=(named,)).delete == ()
    assert rig.plan().delete == (named,)


def test_the_grace_period_keeps_a_young_object_and_the_boundary_is_inclusive(rig: _Rig) -> None:
    planted = _plant(rig)
    path = rig.store.object_path(planted)
    os.utime(path, (5000.0, 5000.0))
    assert rig.plan(grace_seconds=100.0, now=5100.0).delete == (planted,)
    young = rig.plan(grace_seconds=100.0, now=5099.0)
    assert young.delete == ()
    assert young.too_young == (planted,)
    assert rig.collect(young) == ()
    assert rig.store.contains(planted)
    with pytest.raises(StoreError, match="grace period is negative"):
        rig.plan(grace_seconds=-1.0)


def test_collect_removes_exactly_the_plan(rig: _Rig) -> None:
    listed = _plant(rig, 3.0)
    plan = rig.plan()
    later = _plant(rig, 4.0)
    assert rig.collect(plan) == (listed,)
    assert rig.store.contains(later)
    assert rig.collect(plan) == ()


def test_a_damaged_kept_object_refuses_the_plan(rig: _Rig) -> None:
    diamond = _Diamond(rig)
    assert rig.commit(diamond.final_doc).stored
    planted = _plant(rig)
    path = rig.store.object_path(diamond.joined)
    path.write_bytes(path.read_bytes().replace(b"1", b"2", 1))
    with pytest.raises(StoreError, match="damaged"):
        rig.plan()
    assert rig.store.contains(planted)


@pytest.mark.parametrize("which", ["runs", "operations", "annotations"])
def test_a_log_with_a_torn_last_line_refuses_the_plan(rig: _Rig, which: str) -> None:
    _plant(rig)
    log = {
        "runs": rig.runs.path,
        "operations": rig.operations.path,
        "annotations": rig.annotations.path,
    }[which]
    log.write_bytes(b'{"half": ')
    with pytest.raises((StoreError, ValueError)):
        rig.plan()
    assert len(rig.store.ids()) == 1


def test_a_stray_file_in_the_refs_folder_refuses_the_plan(rig: _Rig) -> None:
    planted = _plant(rig)
    rig.refs.root.mkdir()
    (rig.refs.root / "oops").write_text("x", encoding="ascii")
    with pytest.raises(StoreError, match="not a ref"):
        rig.plan()
    assert rig.store.contains(planted)


def test_an_empty_project_has_nothing_to_collect(rig: _Rig) -> None:
    assert rig.plan() == GcPlan()


def test_the_store_lists_only_object_files(rig: _Rig) -> None:
    planted = _plant(rig)
    shard = rig.store.object_path(planted).parent
    (shard / ".hidden.0123456789abcdef.tmp").write_bytes(b"x")
    (shard / "readme.json").write_bytes(b"x")
    wrong = rig.store.root / "objects" / "zz"
    wrong.mkdir()
    (wrong / ("00" * 32 + ".json")).write_bytes(b"x")
    assert rig.store.ids() == (planted,)
    assert rig.store.delete(planted)
    assert not rig.store.delete(planted)
    with pytest.raises(StoreError, match="not a content id"):
        rig.store.delete("sha256:abc")


class _Node(Document):
    DOC_TYPE: ClassVar[str] = "gc_node"
    SCHEMA_VERSION: ClassVar[SchemaVer] = SchemaVer.parse("1-0-0")

    label: int
    parents: tuple[ContentHash, ...] = ()
    provenance: str | None = None


@st.composite
def _dags(draw: st.DrawFn) -> tuple[list[tuple[int, ...]], list[int]]:
    size = draw(st.integers(min_value=1, max_value=14))
    edges = [
        tuple(sorted(draw(st.sets(st.integers(0, node - 1), max_size=3)))) if node else ()
        for node in range(size)
    ]
    roots = draw(st.lists(st.integers(0, size - 1), max_size=4, unique=True))
    return edges, roots


@pytest.fixture(name="_known_nodes", scope="module", autouse=True)
def _nodes_are_a_known_type() -> Iterator[None]:
    """Let the collection read `_Node` documents, as if a release had registered the type."""
    registry = Registry()
    for model in (RawSignal, PreparedSignal, DerivedTable, _Node):
        registry.register(model)
    registry.register(ModelledResult, chain=MODELLED_RESULT_CHAIN)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(gc, "REGISTRY", registry)
        yield


@settings(max_examples=60, deadline=None)
@given(dag=_dags())
def test_collection_keeps_exactly_what_scipy_finds_reachable(
    dag: tuple[list[tuple[int, ...]], list[int]], tmp_path_factory: pytest.TempPathFactory
) -> None:
    """The kept set equals scipy's reachable set; the rest is deleted, nothing else is."""
    edges, roots = dag
    rig = _Rig(tmp_path_factory.mktemp("dag"))
    ids: list[str] = []
    for label, parents in enumerate(edges):
        node = _Node(label=label, parents=tuple(ids[p] for p in parents))
        ids.append(rig.store.put(node))
        os.utime(rig.store.object_path(ids[-1]), (LONG_AGO, LONG_AGO))
    size = len(edges)
    rows = [node for node, parents in enumerate(edges) for _ in parents]
    cols = [parent for parents in edges for parent in parents]
    graph = csr_array((np.ones(len(rows)), (rows, cols)), shape=(size, size))
    reachable: set[int] = set()
    for root in roots:
        reachable |= set(breadth_first_order(graph, root, directed=True, return_predecessors=False))
        rig.refs.set(f"heads/n{root}", ids[root])
    plan = rig.plan()
    assert set(plan.keep) == {ids[node] for node in reachable}
    assert set(plan.delete) == {ids[node] for node in range(size)} - set(plan.keep)
    rig.collect(plan)
    assert set(rig.store.ids()) == {ids[node] for node in reachable}


def test_sf_commit_of_a_merge_writes_one_verdict_ref_in_the_project(tmp_path: Path) -> None:
    """The notebook door: read two files, merge them, commit; the project's refs hold 1 verdict."""
    folder = tmp_path / "project"
    folder.mkdir()
    x = np.linspace(7100.0, 7120.0, 41)
    for number, scale in ((1, 1.0), (2, 1.1)):
        rows = [f"{a:.3f},{scale * np.exp(-((a - 7110.0) ** 2)):.6f}" for a in x]
        (folder / f"scan{number}.csv").write_text(
            "\n".join(["energy,intensity", *rows]) + "\n", encoding="utf-8"
        )
    init_project(folder)
    session = sf.open_project(folder)
    options = ColumnsOptions(
        table=TableFormat(delimiter=",", header_rows=1), axis_unit="eV", value_unit="a.u."
    )
    ids: list[str] = []
    for number in (1, 2):
        path = ProjectPath.model_validate(f"scan{number}.csv")
        ids.append(sf.read(path=path, options=options, project=session).content_ids[0])
    assert session.refs.all() == {}

    merged = sf.merge(sources=(ids[0], ids[1]), weighting="equal", project=session)
    sf.commit(target=merged.content_id, project=session)

    assert session.refs.all() == {verdict_name(merged.content_id): merged.content_id}


def test_an_id_a_kept_object_names_outside_parents_keeps_that_object(rig: _Rig) -> None:
    """The walk follows every id of the envelope, not only ``parents`` (a row's provenance)."""
    child = _plant(rig, 3.0)
    holder = rig.store.put(_Node(label=1, provenance=child))
    os.utime(rig.store.object_path(holder), (LONG_AGO, LONG_AGO))
    rig.refs.set("heads/holder", holder)
    plan = rig.plan()
    assert plan.delete == ()
    assert set(plan.keep) == {holder, child}


def test_a_listed_object_that_a_root_names_by_collection_time_stays(rig: _Rig) -> None:
    planted = _plant(rig)
    plan = rig.plan()
    assert plan.delete == (planted,)
    rig.refs.set("heads/late", planted)
    assert rig.collect(plan) == ()
    assert rig.store.contains(planted)


def test_a_log_id_spelled_with_json_escapes_is_still_a_root(rig: _Rig) -> None:
    named = _plant(rig, 3.0)
    unnamed = _plant(rig, 4.0)
    line = RunEntry(run_id=new_run_id(), status="stored", content_id=named).model_dump_json()
    escaped = line.replace("sha256:", "sha256\\u003a")
    assert escaped != line
    rig.runs.path.write_text(escaped + "\n", encoding="utf-8")
    assert rig.runs.entries()[0].content_id == named
    plan = rig.plan()
    assert plan.delete == (unnamed,)
    assert plan.keep == (named,)


def test_a_whole_entry_without_its_newline_refuses_the_plan_too(rig: _Rig) -> None:
    named = _plant(rig)
    line = RunEntry(run_id=new_run_id(), status="stored", content_id=named).model_dump_json()
    rig.runs.path.write_text(line, encoding="utf-8")
    with pytest.raises(StoreError, match="last line of the run ledger is cut short"):
        rig.plan()
    assert rig.store.contains(named)


def test_a_log_line_that_is_not_json_refuses_the_plan(rig: _Rig) -> None:
    planted = _plant(rig)
    rig.runs.path.write_text("not json\n", encoding="utf-8")
    with pytest.raises(StoreError, match="line 1 of the run ledger is not JSON"):
        rig.plan()
    assert rig.store.contains(planted)


def test_a_refs_namespace_that_cannot_be_listed_refuses_the_plan(
    rig: _Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    named = _plant(rig)
    rig.refs.set("heads/keep", named)
    real = Path.iterdir

    def refusing(self: Path) -> object:
        if self.name == "heads":
            raise PermissionError(13, "denied")
        return real(self)

    monkeypatch.setattr(Path, "iterdir", refusing)
    with pytest.raises(StoreError, match="cannot be listed"):
        rig.plan()


def test_a_shard_that_is_a_link_is_not_swept(tmp_path: Path) -> None:
    mine, other = _Rig(tmp_path / "mine"), _Rig(tmp_path / "other")
    foreign = _plant(other)
    shard = other.store.object_path(foreign).parent
    (mine.store.root / "objects").mkdir(parents=True)
    (mine.store.root / "objects" / shard.name).symlink_to(shard, target_is_directory=True)
    assert mine.store.ids() == ()
    assert mine.collect(mine.plan()) == ()
    assert other.store.contains(foreign)


def test_a_session_refuses_a_workspace_over_other_refs(tmp_path: Path) -> None:
    folder = tmp_path / "project"
    folder.mkdir()
    init_project(folder)
    session = sf.open_project(folder)
    for refs in (None, RefStore(root=tmp_path / "elsewhere")):
        with pytest.raises(ValueError, match="only a workspace over its own stores"):
            session.replace_workspace(session.workspace.model_copy(update={"refs": refs}))
    session.replace_workspace(session.workspace)


def test_a_commit_that_fails_at_the_commit_point_leaves_no_ref(
    rig: _Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    diamond = _Diamond(rig)

    def failing(_self: RunLedger, _entry: RunEntry) -> RunEntry:
        raise OSError(28, "no space")

    monkeypatch.setattr(RunLedger, "append", failing)
    with pytest.raises(OSError, match="no space"):
        rig.commit(diamond.final_doc, into="best")
    assert rig.refs.all() == {}


def test_a_stray_entry_of_the_refs_folder_is_named_with_the_way_out(tmp_path: Path) -> None:
    refs = RefStore(root=tmp_path / "refs")
    refs.root.mkdir()
    (refs.root / "stray.txt").write_text("")
    with pytest.raises(StoreError) as raised:
        refs.all()
    assert (raised.value.problem, raised.value.next_step) == (
        "the refs folder holds 'stray.txt', which is not a ref",
        "remove it or restore the refs folder",
    )
