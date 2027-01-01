"""The figure index: one entry per (draft, target), rebuildable, stale-aware.

The oracle for a digest is `figure_digest(build(...))` computed here from the same draft in a
fresh Python process, and a hand-written expectation of which entries appear and change.
"""

import json
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import pytest
from pydantic import ValidationError

from spectrafit.project.identities import Digest, result_digest_of_body
from spectrafit.show.build import build
from spectrafit.show.draft import NEUTRAL, AxisDraft, FigureDraft, LineDraft, PanelDraft, Target
from spectrafit.show.index import FigureIndex, FigureSource, IndexEntry, build_index, check_index
from spectrafit.show.spec import figure_digest

WIDE = NEUTRAL.model_copy(update={"id": "wide", "width_mm": 180.0})
SLOPES = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0)


def _digest(label: str) -> Digest:
    return result_digest_of_body("fit_result", {"label": label})


def _draft(slope: float) -> FigureDraft:
    panel = PanelDraft(
        x=AxisDraft(label="x", unit="eV"),
        y=AxisDraft(label="y", unit="counts"),
        layers=(LineDraft(x=(0.0, 1.0, 2.0), y=(0.0, slope, 2.0 * slope)),),
    )
    return FigureDraft(panels=(panel,), description=f"slope {slope}")


def _source(slope: float, target: Target, result: str | None = None) -> FigureSource:
    return FigureSource(
        name=f"slope-{slope:g}",
        draft=_draft(slope),
        target=target,
        result_digest=_digest(result or f"r{slope:g}"),
        caption=f"Line of slope {slope:g}",
    )


def _project() -> tuple[FigureSource, ...]:
    return tuple(_source(s, t) for s in SLOPES for t in (NEUTRAL, WIDE))


def test_index_lists_each_of_12_figures_once_with_digest_result_and_caption() -> None:
    sources = _project()
    index = build_index(sources)
    assert len(index.entries) == 12
    keys = {(e.name, e.target_id) for e in index.entries}
    assert len(keys) == 12
    assert keys == {(f"slope-{s:g}", t) for s in SLOPES for t in ("neutral", "wide")}
    for source in sources:
        (entry,) = (
            e for e in index.entries if (e.name, e.target_id) == (source.name, source.target.id)
        )
        assert entry.digest == figure_digest(build(source.draft, source.target))
        assert entry.result_digest == source.result_digest
        assert entry.caption == source.caption
    assert len({e.digest for e in index.entries}) == 12  # 12 distinct figures, 12 digests


def test_two_sources_with_one_name_and_target_are_refused() -> None:
    with pytest.raises(ValueError, match=r"slope-1.*neutral"):
        build_index((_source(1.0, NEUTRAL), _source(1.0, NEUTRAL, result="other")))


def test_entry_refuses_a_malformed_digest_and_an_empty_caption() -> None:
    entry = build_index((_source(1.0, NEUTRAL),)).entries[0]
    with pytest.raises(ValidationError):
        IndexEntry(**{**entry.model_dump(), "digest": "sha256:xyz"})
    with pytest.raises(ValidationError):
        IndexEntry(**{**entry.model_dump(), "caption": " "})


_REBUILD = """
import sys
from spectrafit.show.build import build
from spectrafit.show.index import FigureSource
from spectrafit.show.spec import figure_digest
for line in sys.stdin.read().splitlines():
    source = FigureSource.model_validate_json(line)
    print(figure_digest(build(source.draft, source.target)))
"""


def test_entries_rebuilt_in_a_fresh_process_give_the_listed_digest(tmp_path: Path) -> None:
    sources = _project()
    index = build_index(sources)
    done = subprocess.run(  # noqa: S603  # fixed interpreter, fixed script
        [sys.executable, "-I", "-c", _REBUILD],
        input="\n".join(s.model_dump_json() for s in sources),
        capture_output=True,
        text=True,
        check=True,
        cwd=tmp_path,
    )
    rebuilt = done.stdout.split()
    assert rebuilt == [e.digest for e in _entries_in_order(index, sources)]
    assert len(rebuilt) == 12


def _entries_in_order(index: FigureIndex, sources: Sequence[FigureSource]) -> list[IndexEntry]:
    by_key = {(e.name, e.target_id): e for e in index.entries}
    return [by_key[(s.name, s.target.id)] for s in sources]


def test_an_unchanged_project_checks_clean() -> None:
    sources = _project()
    assert check_index(build_index(sources), sources) == ()


def test_a_changed_result_is_flagged_stale_and_a_changed_figure_is_flagged_digest() -> None:
    sources = list(_project())
    index = build_index(sources)
    sources[3] = _source(2.0, WIDE, result="refit")  # same figure, new result
    sources[4] = _source(3.0, NEUTRAL).model_copy(update={"draft": _draft(9.0)})  # new figure
    findings = check_index(index, sources)
    got = {(f.name, f.target_id, f.kind) for f in findings}
    assert got == {("slope-2", "wide", "stale"), ("slope-3", "neutral", "digest")}
    assert len(findings) == 2  # the other 10 entries stay silent and clean


def test_a_source_missing_from_the_index_and_an_entry_without_source_are_flagged() -> None:
    sources = _project()
    index = build_index(sources)
    findings = check_index(index, (*sources[:-1], _source(7.0, NEUTRAL)))
    assert {(f.name, f.target_id, f.kind) for f in findings} == {
        ("slope-6", "wide", "orphan"),
        ("slope-7", "neutral", "missing"),
    }


def test_adding_one_figure_adds_one_entry_and_changes_no_other() -> None:
    sources = _project()
    before = build_index(sources)
    after = build_index((*sources, _source(7.0, NEUTRAL)))
    assert len(after.entries) == len(before.entries) + 1
    added = [e for e in after.entries if e not in before.entries]
    assert [(e.name, e.target_id) for e in added] == [("slope-7", "neutral")]
    assert [e for e in after.entries if e in before.entries] == list(before.entries)


def test_deleting_one_figure_removes_one_entry_and_changes_no_other() -> None:
    sources = _project()
    before = build_index(sources)
    after = build_index(sources[:5] + sources[6:])
    gone = [e for e in before.entries if e not in after.entries]
    assert [(e.name, e.target_id) for e in gone] == [(sources[5].name, sources[5].target.id)]
    assert len(after.entries) == 11
    assert all(e in before.entries for e in after.entries)


def test_the_index_does_not_depend_on_the_order_of_the_sources_and_round_trips() -> None:
    sources = _project()
    forward = build_index(sources)
    assert build_index(tuple(reversed(sources))) == forward
    assert type(forward).model_validate_json(forward.model_dump_json()) == forward
    assert json.loads(forward.model_dump_json())["entries"][0]["name"] == "slope-1"


def test_empty_and_single_figure_projects() -> None:
    assert build_index(()).entries == ()
    assert len(build_index((_source(1.0, NEUTRAL),)).entries) == 1
