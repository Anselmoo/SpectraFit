"""`sf show result`: which result it takes, what it refuses, and that every advice runs."""

import json
import re
import shlex
from pathlib import Path
from typing import Final

import pytest
from tests.test_settings_state import _bare_logging
from tests.test_show_result import (
    MODEL,
    OPTIONS,
    _bound,
    _one_fit,
    _peak,
    _show,
    _write_csv,
)

from spectrafit import _facade as sf
from spectrafit.cli import _exit_codes as codes
from spectrafit.cli import main
from spectrafit.cli._adapter import _with_labels
from spectrafit.fitting.summary import FitStatistics
from spectrafit.fitting.types import FitResult, JointFitResult
from spectrafit.model.components import FitModel, GaussianPeak, RatioTie, qualified
from spectrafit.prep.mask import Ranges, XRange
from spectrafit.project.session import ProjectSession, init_project
from spectrafit.project.tiers import ModelledResult, PreparedSignal
from spectrafit.show.result_step import StoredFit
from spectrafit.steps import Step
from spectrafit.steps.paths import ProjectPath

_FULL: Final = re.compile(r"sha256:[0-9a-f]{64}")
_COMMAND: Final = re.compile(r"sf show result --target (sha256:[0-9a-f]{64}|<[a-z ]+>)")


@pytest.fixture(autouse=True)
def _no_project_from_outside(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SPECTRAFIT_PROJECT", raising=False)


def _run(capsys: pytest.CaptureFixture[str], *args: str) -> tuple[int, str, str]:
    capsys.readouterr()
    code = main(list(args))
    shown = capsys.readouterr()
    return code, shown.out, shown.err


def _project(root: Path, *columns: str) -> ProjectSession:
    init_project(root)
    peaks = [(name, _peak(7110.0, place)) for place, name in enumerate(columns)]
    for name, values in peaks:
        _write_csv(root, f"{name}.csv", [(name, values)])
    session = _bound(root)
    for name, _ in peaks:
        sf.read(path=ProjectPath.model_validate(f"{name}.csv"), options=OPTIONS, project=session)
    return session


def _fit(session: ProjectSession, source: str, model: FitModel = MODEL) -> str:
    fitted = sf.fit(source=source, model=model, project=session)
    assert fitted.result_id is not None
    sf.commit(target=fitted.result_id, project=session)
    return fitted.result_id


def _joint(session: ProjectSession, *sources: str) -> str:
    ids = tuple(
        sf.read(
            path=ProjectPath.model_validate(f"{name}.csv"), options=OPTIONS, project=session
        ).content_ids[0]
        for name in sources
    )
    fitted = sf.joint(sources=ids, model=MODEL, project=session)
    assert fitted.result_id is not None
    sf.commit(target=fitted.result_id, project=session)
    return fitted.result_id


def _object(root: Path, content_id: str) -> Path:
    (found,) = (root / ".spectrafit" / "store").rglob(f"*{content_id[-60:]}*")
    return found


def _fit_of(session: ProjectSession, target: str = "") -> FitResult | JointFitResult:
    fit = sf.result(target=target, project=session).fit
    assert fit is not None
    return fit


def _parents(session: ProjectSession) -> tuple[str, ...]:
    stored = _fit_of(session).result
    assert stored is not None
    return stored.parents


@pytest.mark.parametrize("damage", ["deleted", "truncated", "altered"])
def test_a_damaged_newest_result_is_never_replaced_by_an_older_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], damage: str
) -> None:
    session = _project(tmp_path, "a", "b")
    older, newest = _fit(session, "a"), _fit(session, "b")
    stored = _object(tmp_path, newest)
    if damage == "deleted":
        stored.unlink()
    elif damage == "truncated":
        stored.write_bytes(stored.read_bytes()[:100])
    else:
        stored.write_bytes(stored.read_bytes().replace(b'"a.u."', b'"b.u."', 1))
    for args in ((), ("--target", "b"), ("--target", "nothing")):
        code, out, err = _show(tmp_path, capsys, *args)
        assert (code, out) == (codes.IO_ERROR, "")
        assert newest in err
    code, out, err = _show(tmp_path, capsys, "--target", newest)
    assert (code, out) == (codes.IO_ERROR, "")
    command = _COMMAND.search(_show(tmp_path, capsys)[2])
    assert command is not None
    assert command[1] == older
    code, out, err = _show(tmp_path, capsys, "--target", command[1])
    assert (code, err) == (0, "")
    assert "fit of 'a' from a.csv" in out


def test_a_damaged_older_result_does_not_hide_a_newer_one_of_the_name(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    session = _project(tmp_path, "a", "b")
    older, _ = _fit(session, "a"), _fit(session, "b")
    _object(tmp_path, older).unlink()
    for args in ((), ("--target", "b")):
        code, out, _ = _show(tmp_path, capsys, *args)
        assert code == 0
        assert "fit of 'b' from b.csv" in out
    code, out, err = _show(tmp_path, capsys, "--target", "a")
    assert (code, out) == (codes.IO_ERROR, "")
    assert older in err


def test_no_log_level_hides_damage_beside_the_shown_result(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    session = _project(tmp_path, "a", "b")
    older, _ = _fit(session, "a"), _fit(session, "b")
    stored = _object(tmp_path, older)
    stored.write_bytes(stored.read_bytes().replace(b'"a.u."', b'"b.u."', 1))
    settings = tmp_path / "spectrafit.toml"
    settings.write_text('[project]\nlog_level = "error"\n', encoding="utf-8")
    _bare_logging(monkeypatch)
    code, out, err = _show(tmp_path, capsys, "--target", "b")
    assert code == 0
    assert "fit of 'b' from b.csv" in out
    assert "a stored result cannot be read" in err
    (tmp_path / ".spectrafit" / "labels.jsonl").write_text("damaged\n", encoding="utf-8")
    code, _, err = _show(tmp_path, capsys)
    assert code == 0
    assert "the newest result is shown without labels" in err


def test_a_stored_again_result_is_the_newest(tmp_path: Path) -> None:
    session = _project(tmp_path, "a", "b")
    first, _ = _fit(session, "a"), _fit(session, "b")
    sf.commit(target=first, project=session)
    assert sf.result(project=session).content_id == first


def test_a_name_of_a_single_and_a_joint_fit_lists_ids_that_work(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    session = _project(tmp_path, "a", "b")
    single_a, _, joint = _fit(session, "a"), _fit(session, "b"), _joint(session, "a", "b")
    code, out, err = _show(tmp_path, capsys, "--target", "a")
    assert (code, out) == (codes.DATA, "")
    assert set(_FULL.findall(err)) == {single_a, joint}
    assert f"{single_a} (single fit of 'a' from a.csv, stored 20" in err
    assert f"{joint} (joint fit of " in err
    for content_id, kind in ((single_a, "single fit"), (joint, "joint fit")):
        code, out, err = _show(tmp_path, capsys, "--target", content_id)
        assert (code, err) == (0, "")
        assert f"{kind} stored 20" in out
        assert not _FULL.search(out)
        assert "content_id" in out
    code, out, err = _show(tmp_path, capsys, "--target", joint, "--json")
    assert StoredFit.model_validate_json(out).content_id == joint
    assert StoredFit.model_validate_json(out).statistics.n_points == 402


def test_every_advised_command_runs(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    project = ("--project", str(tmp_path))
    init_project(tmp_path)
    code, _, err = _run(capsys, "show", "result", *project)
    assert code == codes.NOT_FOUND
    assert "sf fit fit --source <label> --model <model> and store it" in err
    assert "sf project commit --target <result_id>" in err
    _write_csv(tmp_path, "one.csv", [("one", _peak(7110.0, 5))])
    read = ("--path", "one.csv", "--options", OPTIONS.model_dump_json(), "--yes")
    assert _run(capsys, "read", "read", *project, *read)[0] == 0
    fit = ("fit", "fit", *project, "--source", "one", "--model", MODEL.model_dump_json(), "--yes")
    code, out, _ = _run(capsys, *fit)
    assert code == 0
    (line,) = [line for line in out.splitlines() if line.startswith("next: sf project commit")]
    words = shlex.split(line.removeprefix("next: sf "))
    result_id = words[words.index("--target") + 1]
    assert _run(capsys, *words, "--yes")[0] == 0
    assert _run(capsys, "show", "result", *project)[0] == 0
    listing = ("project", "find-documents", *project, "--doc-type", '"modelled_result"', "--json")
    code, out, _ = _run(capsys, *listing)
    assert code == 0
    assert result_id in out
    assert _run(capsys, "project", "run-states", *project)[0] == 0
    manual = (Path(__file__).parents[1] / "docs" / "manual" / "project.md").read_text("utf-8")
    assert (
        f"sf project find-documents --doc-type {shlex.quote(json.dumps('modelled_result'))}"
        in manual
    )


def test_a_fit_that_was_only_recorded_says_so_and_how_to_keep_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    session = _project(tmp_path, "a", "b")
    ids = [
        sf.read(
            path=ProjectPath.model_validate(f"{name}.csv"), options=OPTIONS, project=session
        ).content_ids[0]
        for name in ("a", "b")
    ]
    project = ("--project", str(tmp_path), "--model", MODEL.model_dump_json(), "--yes")
    typed: list[list[str]] = []
    for command in (("fit", "--source", "a"), ("joint", "--sources", json.dumps(ids))):
        code, out, err = _run(capsys, "fit", *command, *project)
        assert (code, err) == (0, "")
        first = out.splitlines()[0]
        assert "committed" not in first
        assert "recorded as operation " in first
        assert "the result is not stored" in first
        (line,) = [line for line in out.splitlines() if line.startswith("next: sf project commit")]
        typed.append(shlex.split(line.removeprefix("next: ")))
    assert not list(session.runs.entries())
    for words in typed:
        code, _, err = _run(capsys, *words[1:], "--yes")
        assert code == 0, err
    assert len(list(session.runs.entries())) == 2


def test_a_superseded_input_marks_the_result(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    session = _project(tmp_path, "a")
    _fit(session, "a")
    assert "stale" not in _show(tmp_path, capsys)[1]
    assert sf.result(project=session).run_state == "current"
    (old,) = _parents(session)
    _write_csv(tmp_path, "a.csv", [("a", _peak(7108.0, 9))])
    read = sf.read(path=ProjectPath.model_validate("a.csv"), options=OPTIONS, project=session)
    sf.supersede(old=old, new=read.content_ids[0], project=session)
    code, out, err = _show(tmp_path, capsys)
    assert (code, err) == (0, "")
    assert "STALE: " in out
    shown = sf.result(project=session)
    assert (shown.run_state, shown.superseded_by) == ("stale", None)


def test_a_superseded_result_names_its_mark(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    session = _project(tmp_path, "a", "b")
    old, new = _fit(session, "a"), _fit(session, "b")
    sf.supersede(old=old, new=new, project=session)
    code, out, _ = _show(tmp_path, capsys, "--target", old)
    assert code == 0
    assert "SUPERSEDED: " in out
    assert sf.result(target=old, project=session).superseded_by == new
    assert "SUPERSEDED" not in _show(tmp_path, capsys)[1]


def test_json_states_what_the_text_states(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    session = _project(tmp_path, "a", "b")
    profiled = sf.fit(
        source="a",
        model=MODEL,
        profile=(qualified(MODEL.components[0], "center"),),
        project=session,
    )
    assert profiled.result_id is not None
    sf.commit(target=profiled.result_id, project=session)
    for content_id in (profiled.result_id, _joint(session, "a", "b")):
        text = _show(tmp_path, capsys, "--target", content_id)[1].splitlines()
        shown = StoredFit.model_validate_json(
            _show(tmp_path, capsys, "--target", content_id, "--json")[1]
        )
        told = [
            line
            for line in text
            if "robust" in line
            or "interval" in line
            or "noise" in line
            or "spectra" in line
            or line.startswith("  s")
        ]
        assert told
        named = {_with_labels(note, {"project": str(tmp_path)}) for note in shown.notes}
        assert set(told) <= named
        fitted = _fit_of(session, content_id)
        assert shown.warnings == fitted.shown_warnings
        assert shown.derived == fitted.derived
        assert shown.derived


def test_the_reason_of_a_tied_parameter_is_in_the_json(tmp_path: Path) -> None:
    session = _project(tmp_path, "a")
    peak, background = MODEL.components
    assert isinstance(peak, GaussianPeak)
    first, other = peak.model_copy(), peak.model_copy(update={"id": "q"})
    second = other.model_copy(
        update={
            "center": peak.center.model_copy(update={"value": 7112.0}),
            "sigma": peak.sigma.model_copy(update={"vary": False}),
        }
    )
    tie = RatioTie(target=second.ref.sigma, source=first.ref.sigma, factor=1.0)
    _fit(session, "a", FitModel(components=(first, second, background), ties=(tie,)))
    notes = sf.result(project=session).notes
    target, followed = qualified(second, "sigma"), qualified(first, "sigma")
    assert any(line.startswith(f"  {target}: ") and followed in line for line in notes)


def test_a_result_on_a_prepared_signal_names_its_file(tmp_path: Path) -> None:
    session = _project(tmp_path, "a")
    (source,) = sf.read(
        path=ProjectPath.model_validate("a.csv"), options=OPTIONS, project=session
    ).content_ids
    regions = Ranges(ranges=(XRange(lo=7100.0, hi=7101.95),))
    preview = sf.mask(source=source, methods=(regions,), reason="edge", project=session)
    assert isinstance(preview.signal, PreparedSignal)
    prepared = session.store.put(preview.signal)
    sf.commit(target=prepared, project=session)
    _fit(session, prepared)
    shown = sf.result(project=session)
    assert shown.signals[0].path == "a.csv"
    assert shown.statistics.n_points == 181
    assert shown.statistics.dof == 177


@pytest.mark.parametrize(
    ("statistics", "expected"),
    [
        (
            FitStatistics(n_points=5, dof=0, rss=2.0, chi2=2.0, reduced_chi2=None, deviance=None),
            ["  chi2: 2", "  reduced chi2: not available"],
        ),
        (
            FitStatistics(n_points=5, dof=1, rss=2.0, chi2=None, reduced_chi2=None, deviance=3.5),
            ["  deviance: 3.5"],
        ),
        (
            FitStatistics(n_points=5, dof=1, rss=None, chi2=None, reduced_chi2=None, deviance=None),
            [],
        ),
    ],
)
def test_the_lines_of_the_statistics(statistics: FitStatistics, expected: list[str]) -> None:
    head = ["statistics", "  points: 5", f"  degrees of freedom: {statistics.dof}"]
    assert statistics.lines() == [*head, *expected]


def test_the_statistics_block_reads_as_written(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    session = _one_fit(tmp_path, [7109.0])
    rss = sf.result(project=session).statistics.rss
    out = _show(tmp_path, capsys)[1].splitlines()
    block = out[out.index("statistics") :]
    assert block == [
        "statistics",
        "  points: 201",
        "  degrees of freedom: 197",
        f"  residual sum of squares (no sigma given): {rss:.6g}",
    ]


@pytest.mark.parametrize("part", ["value", "unit", "conditional_on", "uncertainty"])
def test_any_stored_part_that_is_not_made_again_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], part: str
) -> None:
    session = _project(tmp_path, "a")
    content_id = _fit(session, "a")
    fetch = ProjectSession.fetch

    def other(bound: ProjectSession, wanted: str) -> object:
        document = fetch(bound, wanted)
        if wanted != content_id or not isinstance(document, ModelledResult):
            return document
        if part == "uncertainty":
            assert document.residual_correlation is not None
            return document.model_copy(update={"residual_correlation": None})
        first, *rest = document.parameters
        changed = {
            "value": first.value * (1.0 + 1e-9),
            "unit": "b.u.",
            "conditional_on": (qualified(MODEL.components[1], "c"),),
        }[part]
        return document.model_copy(
            update={"parameters": (first.model_copy(update={part: changed}), *rest)}
        )

    monkeypatch.setattr(ProjectSession, "fetch", other)
    code, out, err = _show(tmp_path, capsys)
    assert (code, out) == (codes.DATA, "")
    assert f"'a' from a.csv ({content_id})" in err


def test_a_stored_value_within_the_replay_bound_is_shown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = _project(tmp_path, "a")
    content_id = _fit(session, "a")
    fetch = ProjectSession.fetch

    def other(bound: ProjectSession, wanted: str) -> object:
        document = fetch(bound, wanted)
        if wanted != content_id or not isinstance(document, ModelledResult):
            return document
        first, *rest = document.parameters
        moved = first.model_copy(update={"value": first.value * (1.0 + 4e-13)})
        return document.model_copy(update={"parameters": (moved, *rest)})

    monkeypatch.setattr(ProjectSession, "fetch", other)
    assert sf.result(project=session).content_id == content_id


def test_an_unknown_name_says_what_becomes_of_a_batch(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    session = _project(tmp_path, "a")
    _fit(session, "a")
    code, _, err = _show(tmp_path, capsys, "--target", "v")
    assert code == codes.NOT_FOUND
    assert "a batch (run_selection) stores no result" in err
    assert "ResultsTable" in err
    del session


def test_a_step_that_is_not_kept_names_the_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    session = _project(tmp_path, "a")
    content_id = _fit(session, "a")

    def none(*_: object) -> Step | None:
        return None

    monkeypatch.setattr("spectrafit.project.recipe.Workspace.step", none)
    code, _, err = _show(tmp_path, capsys)
    assert code == codes.DATA
    assert f"'a' from a.csv ({content_id})" in err
    assert "sf project commit --target <result_id>" in err
