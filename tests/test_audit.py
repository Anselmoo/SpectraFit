"""Consistency audit: one break per method change, named by its split.

A synthetic project of four committed runs changes one kind between run 2 and run 3; the audit
must report exactly that break, in a single project, across beamtimes and across samples, and
none without a change. The solver kind reads the fit settings stored with each result; a result
stored without them is a typed ``not_recorded`` note, never "no break". Most runs are committed
with the in-process replay in place of the fresh-process one, which checks the same digests
faster; one test keeps the fresh process.
"""

import ast
import importlib
import inspect
import itertools
import json
import pkgutil
import re
import textwrap
from collections.abc import Iterator, Sequence
from pathlib import Path
from types import ModuleType
from typing import Final, Literal, assert_never, get_type_hints

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError
from tests.audit_project import AuditProject, RunSpec

from spectrafit.assess.audit import (
    BREAK_KINDS,
    AuditNote,
    BreakKind,
    ConsistencyAudit,
    KindValue,
    MethodBreak,
    RunRecord,
    StaleAuditError,
    audit_consistency,
    audit_records,
    not_recorded,
    project_records,
    recorded,
    single_request_audit,
    solver_value,
    state_digest,
)
from spectrafit.assess.audit_step import AuditConsistency
from spectrafit.project import commit as commit_module
from spectrafit.project.operations import run_view_step
from spectrafit.project.replay import replay_recipe
from spectrafit.project.session import ProjectBindingError, ProjectSession, open_project
from spectrafit.project.tiers import (
    FitSettingsRecord,
    LmSettingsRecord,
    ModelledResult,
    OperationRef,
    ParameterValue,
    TrfSettingsRecord,
)
from spectrafit.report import build as build_module
from spectrafit.report.build import build_report
from spectrafit.report.model import Report, ReportError
from spectrafit.report.renderers import render_html, render_json, render_markdown
from spectrafit.steps.paths import PathPolicy

type Placement = Literal["project", "beamtime", "sample"]

PLACEMENTS: Final[tuple[Placement, ...]] = ("project", "beamtime", "sample")


@pytest.fixture(scope="module")
def project(tmp_path_factory: pytest.TempPathFactory) -> Iterator[AuditProject]:
    """A project whose commits replay in process; built once for the module.

    Yields:
        AuditProject: The project.
    """
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(commit_module, "replay_fresh", replay_recipe)
        yield AuditProject(tmp_path_factory.mktemp("audit") / "project")


def _changed(spec: RunSpec, kind: BreakKind, placement: Placement) -> RunSpec:
    """Return the spec of a run after the change: the kind changed, the group moved."""
    values = spec.model_dump()
    match kind:
        case "calibration":
            values["calibration"] = "cal-b"
        case "normalisation":
            values["normalisation"] = "area"
        case "recipe":
            values["recipe"] = "r2"
        case "solver":
            values["solver"] = "lm"
        case _:
            assert_never(kind)
    match placement:
        case "project":
            pass
        case "beamtime":
            values["beamtime"] = "bt-2"
        case "sample":
            values["sample"] = "s-2"
        case _:
            assert_never(placement)
    return RunSpec.model_validate(values)


def _four_runs(
    project: AuditProject, kind: BreakKind | None, placement: Placement, base: int
) -> tuple[str, ...]:
    """Make four runs with the change, if any, between run 2 and run 3.

    Returns:
        tuple[str, ...]: The four fit results in run order.
    """
    specs = [RunSpec(seed=base + i) for i in range(4)]
    later = specs[2:] if kind is None else [_changed(s, kind, placement) for s in specs[2:]]
    if kind is None and placement != "project":
        later = [
            RunSpec.model_validate({**s.model_dump(), placement: f"{placement}-2"}) for s in later
        ]
    return tuple(project.add(spec) for spec in (*specs[:2], *later))


def _expected_crosses(placement: Placement) -> tuple[str, ...]:
    """The groupings a split in this placement crosses.

    Returns:
        tuple[str, ...]: Empty in a single project, else the placement.
    """
    return () if placement == "project" else (placement,)


@pytest.mark.parametrize("placement", PLACEMENTS)
@pytest.mark.parametrize("kind", BREAK_KINDS)
def test_one_break_per_kind_names_the_split(
    project: AuditProject, kind: BreakKind, placement: Placement
) -> None:
    base = 100 * (BREAK_KINDS.index(kind) + 1) + 10 * PLACEMENTS.index(placement)
    runs = _four_runs(project, kind, placement, base)
    audit = audit_consistency(project.session, runs)
    assert audit.scope == "project"
    assert audit.runs == runs
    assert len(audit.breaks) == 1
    (found,) = audit.breaks
    assert found.kind == kind
    assert (found.before, found.after, found.position) == (runs[1], runs[2], 2)
    assert found.crosses == _expected_crosses(placement)
    for grouping in ("beamtime", "sample"):
        groups = [g for g in audit.groups if g.grouping == grouping]
        moved = grouping == placement
        assert [g.runs for g in groups] == ([runs[:2], runs[2:]] if moved else [runs])
        assert not any(g.mixed for g in groups)


@pytest.mark.parametrize("placement", PLACEMENTS)
def test_a_project_without_a_change_reports_no_break(
    project: AuditProject, placement: Placement
) -> None:
    runs = _four_runs(project, None, placement, base=900 + 10 * PLACEMENTS.index(placement))
    audit = audit_consistency(project.session, runs)
    assert audit.breaks == ()
    assert len(set(runs)) == 4
    assert not [n for n in audit.notes if n.kind == "not_recorded"]


def test_a_settings_change_beside_the_solver_name_is_a_solver_break(
    project: AuditProject,
) -> None:
    specs = [RunSpec(seed=1100), RunSpec(seed=1101), RunSpec(seed=1102, tolerance=1e-10)]
    runs = tuple(project.add(spec) for spec in specs)
    audit = audit_consistency(project.session, runs)
    assert audit.breaks == (MethodBreak(kind="solver", before=runs[1], after=runs[2], position=2),)
    assert not [n for n in audit.notes if n.kind == "not_recorded"]


def test_a_result_without_fit_settings_is_a_solver_note_never_no_break(
    project: AuditProject,
) -> None:
    specs = [
        RunSpec(seed=1200),
        RunSpec(seed=1201, settings_stored=False),
        RunSpec(seed=1202, solver="lm"),
    ]
    runs = tuple(project.add(spec) for spec in specs)
    stored = project.session.fetch(runs[1])
    assert isinstance(stored, ModelledResult)
    assert stored.fit_settings is None
    audit = audit_consistency(project.session, runs)
    assert audit.runs == runs
    assert audit.breaks == (MethodBreak(kind="solver", before=runs[0], after=runs[2], position=2),)
    note = AuditNote(kind="not_recorded", break_kind="solver", runs=(runs[1],))
    assert note in audit.notes
    alone = audit_consistency(project.session, (runs[1],))
    assert alone.breaks == ()
    assert note in alone.notes


def test_breaks_of_several_kinds_keep_a_stable_order(project: AuditProject) -> None:
    specs = [
        RunSpec(seed=1300),
        RunSpec(seed=1301, solver="lm"),
        RunSpec(seed=1302, solver="lm", calibration="cal-b"),
        RunSpec(seed=1303, solver="lm", calibration="cal-b"),
    ]
    runs = tuple(project.add(spec) for spec in specs)
    audit = audit_consistency(project.session, runs)
    assert [(b.kind, b.position) for b in audit.breaks] == [("solver", 1), ("calibration", 2)]
    assert audit_consistency(project.session, runs) == audit
    reopened = open_project(project.session.project.root, policy=PathPolicy.STRICT)
    assert audit_consistency(reopened, runs) == audit


_SHARED: Final = {
    "iteration_limit": st.sampled_from([1, 200]),
    "convergence_tolerance": st.sampled_from([0.0, 1e-8, 1e-6]),
}

_SETTINGS = st.one_of(
    st.builds(LmSettingsRecord, kind=st.just("lm"), **_SHARED),
    st.builds(TrfSettingsRecord, kind=st.just("trf"), **_SHARED),
)
"""Every solver with every option it has, so the test below compares every field."""


def _result(settings: FitSettingsRecord | None) -> ModelledResult:
    """Build a stored fit result with the given settings.

    Returns:
        ModelledResult: One parameter, one parent.
    """
    return ModelledResult(
        parents=("sha256:" + "1" * 64,),
        parameters=(ParameterValue(name="a", value=1.0, unit=""),),
        operation=OperationRef(name="fit", digest="sha256:" + "2" * 64),
        fit_settings=settings,
    )


def test_the_settings_above_hold_every_stored_field() -> None:
    """A field added to a record must join the strategies, or no test compares it."""
    assert set(LmSettingsRecord.model_fields) == {"kind", *_SHARED}
    assert set(TrfSettingsRecord.model_fields) == {"kind", *_SHARED}


@settings(max_examples=100, deadline=None)
@given(first=_SETTINGS, second=_SETTINGS)
def test_solver_values_are_equal_exactly_when_the_settings_are(
    first: FitSettingsRecord, second: FitSettingsRecord
) -> None:
    one, other = solver_value(_result(first)), solver_value(_result(second))
    assert one.status == other.status == "recorded"
    assert (one == other) == (first == second)
    assert solver_value(_result(first)) == one
    assert solver_value(_result(None)) == not_recorded("solver")


@pytest.mark.parametrize("change", [{"iteration_limit": 201}, {"convergence_tolerance": 0.0}])
def test_one_option_alone_makes_another_solver_value(change: dict[str, float]) -> None:
    """The property above draws two settings that differ in one option only now and then."""
    shared = TrfSettingsRecord(kind="trf", iteration_limit=200, convergence_tolerance=1e-8)
    other = shared.model_copy(update=change)
    assert solver_value(_result(shared)) != solver_value(_result(other))


def test_a_fresh_process_commit_is_audited_like_any_other(tmp_path: Path) -> None:
    fresh = AuditProject(tmp_path / "fresh")
    runs = tuple(fresh.add(RunSpec(seed=i, recipe="r1" if i < 2 else "r2")) for i in range(4))
    audit = audit_consistency(fresh.session, runs)
    assert [(b.kind, b.before, b.after) for b in audit.breaks] == [("recipe", runs[1], runs[2])]


def test_a_change_and_its_reversal_are_two_breaks(project: AuditProject) -> None:
    specs = [
        RunSpec(seed=500),
        RunSpec(seed=501, calibration="cal-b"),
        RunSpec(seed=502, calibration="cal-b"),
        RunSpec(seed=503),
    ]
    runs = tuple(project.add(spec) for spec in specs)
    audit = audit_consistency(project.session, runs)
    assert [(b.before, b.after) for b in audit.breaks] == [(runs[0], runs[1]), (runs[2], runs[3])]


def test_a_missing_value_is_a_note_never_no_break(project: AuditProject) -> None:
    specs = [
        RunSpec(seed=600),
        RunSpec(seed=601, calibration=None),
        RunSpec(seed=602, calibration="cal-b"),
    ]
    runs = tuple(project.add(spec) for spec in specs)
    audit = audit_consistency(project.session, runs)
    assert [(b.kind, b.before, b.after, b.position) for b in audit.breaks] == [
        ("calibration", runs[0], runs[2], 2)
    ]
    assert AuditNote(kind="not_recorded", break_kind="calibration", runs=(runs[1],)) in audit.notes


def test_a_missing_group_key_is_a_note_and_a_split_group_is_mixed(project: AuditProject) -> None:
    specs = [
        RunSpec(seed=700, sample="s-1"),
        RunSpec(seed=701, sample="s-2"),
        RunSpec(seed=702, sample="s-1"),
        RunSpec(seed=703, beamtime=None),
    ]
    runs = tuple(project.add(spec) for spec in specs)
    audit = audit_consistency(project.session, runs)
    assert audit.breaks == ()
    samples = {g.key: g for g in audit.groups if g.grouping == "sample"}
    assert list(samples) == ["s-1", "s-2"]
    assert samples["s-1"].runs == (runs[0], runs[2], runs[3])
    assert samples["s-1"].mixed
    assert not samples["s-2"].mixed
    assert AuditNote(kind="group_key_missing", grouping="beamtime", runs=(runs[3],)) in audit.notes


def test_runs_that_are_not_committed_fits_are_left_out_with_a_note(project: AuditProject) -> None:
    committed = project.add(RunSpec(seed=800))
    loose = project.uncommitted(seed=801)
    stored = project.session.fetch(committed)
    assert isinstance(stored, ModelledResult)
    signal = stored.parents[0]
    audit = audit_consistency(project.session, (committed, loose, signal))
    assert audit.runs == (committed,)
    assert audit.notes[:2] == (
        AuditNote(kind="not_committed", runs=(loose,)),
        AuditNote(kind="not_a_fit", runs=(signal,)),
    )


_ASSESS_PAGE: Final = Path(__file__).resolve().parents[1] / "docs" / "manual" / "assess.md"


def _page_example() -> str:
    """Give the first example of the assess chapter, which audits two runs.

    Returns:
        str: The code of the block.
    """
    blocks = re.findall(
        r"^```python\n(.*?)^```$", _ASSESS_PAGE.read_text("utf-8"), re.MULTILINE | re.DOTALL
    )
    return next(iter(blocks))


def test_the_example_of_the_chapter_compares_two_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(commit_module, "replay_fresh", replay_recipe)
    names: dict[str, object] = {}
    exec(_page_example(), names)  # noqa: S102  # the block of our own page
    audit = names["audit"]
    assert isinstance(audit, ConsistencyAudit)
    assert audit.runs == tuple(_ids(names["runs"]))
    assert not [note for note in audit.notes if note.kind == "not_committed"]


def test_the_example_with_fits_of_the_raw_signals_fails_on_the_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both fits are committed and there is no break, but nothing was compared."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(commit_module, "replay_fresh", replay_recipe)
    page = _page_example()
    of_the_raw_signal = page.replace("source=masked.content_id", "source=signal")
    assert of_the_raw_signal != page
    names: dict[str, object] = {}
    with pytest.raises(AssertionError) as caught:
        exec(of_the_raw_signal, names)  # noqa: S102  # the block of our own page
    assert "len(audit.runs) == 2" in page.splitlines()[caught.traceback[-1].lineno]
    audit = names["audit"]
    assert isinstance(audit, ConsistencyAudit)
    assert audit.runs == ()
    assert audit.breaks == ()
    left_out = [note.runs for note in audit.notes if note.kind == "not_committed"]
    assert left_out == [(run,) for run in _ids(names["runs"])]


def _ids(runs: object) -> list[str]:
    assert isinstance(runs, list)
    return [str(run) for run in runs]


def test_the_view_step_audits_the_bound_project_only(project: AuditProject) -> None:
    runs = tuple(project.add(RunSpec(seed=100 + i)) for i in range(2))
    step = AuditConsistency(runs=runs)
    audit = run_view_step(step, ConsistencyAudit, project=project.session, door="library")
    assert audit == audit_consistency(project.session, runs)
    with pytest.raises(ProjectBindingError):
        step.run(None)
    with pytest.raises(ValidationError):
        AuditConsistency(runs=())


def _record(index: int, values: dict[BreakKind, str | None], **groups: str | None) -> RunRecord:
    """Build a typed record: run ``index`` with the given kind values (None: not recorded).

    Returns:
        RunRecord: The record.
    """
    run = "sha256:" + f"{index:064x}"
    fitted = "sha256:" + f"{index + 4096:064x}"
    return RunRecord(
        run=run,
        fitted=fitted,
        values=tuple(
            not_recorded(kind)
            if values.get(kind, "same") is None
            else recorded(kind, values.get(kind, "same"))
            for kind in BREAK_KINDS
        ),
        beamtime=groups.get("beamtime", "bt-1"),
        sample=groups.get("sample", "s-1"),
    )


@pytest.mark.parametrize("placement", PLACEMENTS)
@pytest.mark.parametrize("kind", BREAK_KINDS)
def test_every_comparator_names_the_split_on_typed_records(
    kind: BreakKind, placement: Placement
) -> None:
    moved = {} if placement == "project" else {placement: f"{placement}-2"}
    records = [
        _record(0, {}),
        _record(1, {}),
        _record(2, {kind: "changed"}, **moved),
        _record(3, {kind: "changed"}, **moved),
    ]
    audit = audit_records(records)
    assert [(b.kind, b.before, b.after, b.crosses) for b in audit.breaks] == [
        (kind, records[1].run, records[2].run, _expected_crosses(placement))
    ]
    assert audit_records(records[:2]).breaks == ()


@settings(max_examples=200, deadline=None)
@given(
    values=st.lists(st.one_of(st.none(), st.sampled_from(["a", "b", "c"])), min_size=0, max_size=12)
)
def test_breaks_are_the_changes_between_recorded_neighbours(values: list[str | None]) -> None:
    records = [_record(i, {"solver": value}) for i, value in enumerate(values)]
    audit = audit_records(records)
    kept = [(i, v) for i, v in enumerate(values) if v is not None]
    expected = [
        (records[i].run, records[j].run) for (i, a), (j, b) in itertools.pairwise(kept) if a != b
    ]
    assert [(b.before, b.after) for b in audit.breaks] == expected
    missing = tuple(records[i].run for i, v in enumerate(values) if v is None)
    notes = [n for n in audit.notes if n.kind == "not_recorded"]
    assert notes == (
        [AuditNote(kind="not_recorded", break_kind="solver", runs=missing)] if missing else []
    )


@settings(max_examples=100, deadline=None)
@given(
    first=st.sampled_from(["a", "b"]),
    second=st.sampled_from(["a", "b"]),
    kind=st.sampled_from(BREAK_KINDS),
)
def test_the_state_digest_changes_with_any_value_and_the_order(
    first: str, second: str, kind: BreakKind
) -> None:
    one = [_record(0, {kind: first}), _record(1, {kind: second})]
    other = [_record(0, {kind: "a"}), _record(1, {kind: "a"})]
    assert (state_digest(one) == state_digest(other)) == (first == second == "a")
    assert state_digest(one) != state_digest(one[::-1])
    assert audit_records(one).state_digest == state_digest(one)


def test_a_request_without_a_project_has_an_empty_audit() -> None:
    audit = single_request_audit()
    assert audit.scope == "single_request"
    assert (audit.runs, audit.breaks, audit.notes, audit.groups) == ((), (), (), ())
    assert audit.state_digest == state_digest(())


@pytest.mark.parametrize(
    "bad",
    [
        {"kind": "solver", "status": "recorded"},
        {"kind": "solver", "status": "not_recorded", "value": "0" * 64},
    ],
)
def test_a_value_is_given_exactly_when_recorded(bad: dict[str, str]) -> None:
    with pytest.raises(ValidationError):
        KindValue.model_validate(bad)


def test_a_record_holds_one_value_per_kind_in_order() -> None:
    record = _record(0, {})
    with pytest.raises(ValidationError):
        RunRecord.model_validate(
            {**record.model_dump(), "values": [v.model_dump() for v in record.values[::-1]]}
        )


def test_a_reopened_project_gives_the_same_audit(project: AuditProject) -> None:
    runs = tuple(project.add(RunSpec(seed=100 + i)) for i in range(2))
    reopened = open_project(project.session.project.root, policy=PathPolicy.STRICT)
    assert audit_consistency(reopened, runs) == audit_consistency(project.session, runs)


def test_a_broken_lineage_records_no_recipe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(commit_module, "replay_fresh", replay_recipe)
    small = AuditProject(tmp_path / "small")
    run = small.add(RunSpec(seed=1))
    root = small.session.project.root
    for digest in small.session.plans.digests():
        small.session.store.object_path(digest).unlink()
    audit = audit_consistency(open_project(root, policy=PathPolicy.LOCATE), (run,))
    assert AuditNote(kind="not_recorded", break_kind="recipe", runs=(run,)) in audit.notes


def test_a_fit_of_a_raw_signal_is_not_a_committed_run(project: AuditProject) -> None:
    raw_fit = project.raw_fit(seed=1001)
    audit = audit_consistency(project.session, (raw_fit,))
    assert audit.runs == ()
    assert audit.notes[0] == AuditNote(kind="not_committed", runs=(raw_fit,))


PINNED_RENDERERS: Final = frozenset(
    {
        "spectrafit.report.build.content_digest",
        "spectrafit.report.bundle.bundle_contents",
        "spectrafit.report.bundle.write_bundle",
        "spectrafit.report.renderers.render_html",
        "spectrafit.report.renderers.render_json",
        "spectrafit.report.renderers.render_markdown",
        "spectrafit.report.renderers.render_notebook",
        "spectrafit.report.tables.parameters_csv",
        "spectrafit.report.tables.parameters_sheet",
        "spectrafit.report.tables.report_xlsx",
        "spectrafit.report.tables.statistics_csv",
        "spectrafit.report.tables.statistics_sheet",
    }
)
"""Every public function of `spectrafit.report` that takes a `Report`; a new one fails."""


def _report_functions(modules: Sequence[ModuleType]) -> tuple[set[str], set[str]]:
    """Find the public functions that take a `Report` and those that return one.

    Returns:
        tuple[set[str], set[str]]: Dotted names of the takers and of the makers.
    """
    takers: set[str] = set()
    makers: set[str] = set()
    for module in modules:
        for name, member in vars(module).items():
            if name.startswith("_") or not inspect.isfunction(member):
                continue
            if member.__module__ != module.__name__:
                continue
            hints = get_type_hints(member)
            returned = hints.pop("return", None)
            if Report in hints.values():
                takers.add(f"{module.__name__}.{name}")
            if returned is Report:
                makers.add(f"{module.__name__}.{name}")
    return takers, makers


def _report_modules() -> list[ModuleType]:
    """Import every module of `spectrafit.report`.

    Returns:
        list[ModuleType]: The modules.
    """
    package = importlib.import_module("spectrafit.report")
    return [package] + [
        importlib.import_module(info.name)
        for info in pkgutil.walk_packages(package.__path__, prefix="spectrafit.report.")
    ]


def _calls(source: str, function: str, name: str) -> bool:
    """Tell whether the function ``function`` defined in ``source`` calls ``name``.

    Returns:
        bool: True for a call of that bare name in the function's body.
    """
    tree = ast.parse(textwrap.dedent(source))
    bodies = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == function
    ]
    return any(
        isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == name
        for body in bodies
        for node in ast.walk(body)
    )


@pytest.mark.structural
def test_no_report_without_a_fresh_audit(
    project: AuditProject, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs = tuple(
        project.add(RunSpec(seed=300 + i, recipe="r1" if i < 2 else "r2")) for i in range(4)
    )
    result = project.fits[runs[-1]]
    report = build_report(result, title="Audited", project=project.session, runs=runs)
    assert report.audit == audit_consistency(project.session, runs)
    assert [(b.kind, b.before, b.after) for b in report.audit.breaks] == [
        ("recipe", runs[1], runs[2])
    ]
    added = (*runs, project.add(RunSpec(seed=950, calibration="cal-b", recipe="r2")))
    later = build_report(result, title="Audited", project=project.session, runs=added)
    assert later.audit.state_digest != report.audit.state_digest
    assert later.audit.state_digest == state_digest(project_records(project.session, added)[0])

    root = str(project.session.project.root)
    for text in (render_json(later), render_markdown(later), render_html(later)):
        assert root not in text
        assert "Consistency audit" in text or '"audit"' in text

    def stale(session: ProjectSession, audited: Sequence[str]) -> ConsistencyAudit:
        del session, audited
        return report.audit

    monkeypatch.setattr(build_module, "audit_consistency", stale)
    with pytest.raises(StaleAuditError) as raised:
        build_report(result, title="Audited", project=project.session, runs=added)
    assert root not in str(raised.value)

    takers, makers = _report_functions(_report_modules())
    assert takers == PINNED_RENDERERS
    assert makers == {"spectrafit.report.build.build_report"}
    assert Report.model_fields["audit"].is_required()
    source = inspect.getsource(build_module)
    assert _calls(source, "build_report", "_fresh_audit")
    assert _calls(source, "_fresh_audit", "audit_consistency")
    with pytest.raises(ValidationError):
        Report.model_validate({**json.loads(render_json(later)), "audit": None})


@pytest.mark.structural
def test_the_render_walk_finds_a_planted_renderer() -> None:
    planted = ModuleType("spectrafit.report.planted")

    def render_planted(report: Report) -> str:
        return report.title

    def make_planted() -> Report:
        raise NotImplementedError

    render_planted.__module__ = make_planted.__module__ = planted.__name__
    vars(planted).update(render_planted=render_planted, make_planted=make_planted)
    takers, makers = _report_functions([planted])
    assert takers == {"spectrafit.report.planted.render_planted"}
    assert makers == {"spectrafit.report.planted.make_planted"}
    assert not _calls(inspect.getsource(render_planted), "render_planted", "audit_consistency")


def test_a_report_without_a_project_carries_the_single_request_audit(
    project: AuditProject,
) -> None:
    run = project.add(RunSpec(seed=100))
    report = build_report(project.fits[run], title="Alone")
    assert report.audit == single_request_audit()
    with pytest.raises(ReportError):
        build_report(project.fits[run], title="Alone", runs=(run,))
