"""The report step takes the id of a stored signal or fit result, or the numbers.

Exactly one of the three ways per call. A report by id holds the same numbers as the report of the
same data sent inline, at every door; whatever the project does not hold, or holds as another kind
of document, is refused by name.
"""

import asyncio
import itertools
import json
import math
from pathlib import Path
from typing import Final, Literal

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError
from pydantic import BaseModel, ConfigDict, ValidationError
from tests import test_model_1_results as alpha
from tests.longhand_project import make_project
from tests.prep_signals import SOURCE
from tests.report_fit import CENTER, gaussian_request, model

import spectrafit as sf
from spectrafit.cli import _exit_codes as codes
from spectrafit.cli import app, run_cli
from spectrafit.fitting import LmSettings
from spectrafit.fitting.fit_step import Fit
from spectrafit.mcp import build_server
from spectrafit.project.approval import HumanApproval
from spectrafit.project.conditions import Condition
from spectrafit.project.hashing import content_hash
from spectrafit.project.labels import UnknownLabelError, record_labels
from spectrafit.project.metadata import Metadata, Note
from spectrafit.project.operations import commit_step, run_view_step
from spectrafit.project.recipe import LineageError
from spectrafit.project.session import (
    ProjectBindingError,
    ProjectSession,
    init_project,
    open_project,
)
from spectrafit.project.tiers import ModelledResult, RawSignal
from spectrafit.report.build import content_digest
from spectrafit.report.build_step import ReportBuild
from spectrafit.report.model import Report, ReportError
from spectrafit.steps.paths import PathPolicy

TITLE: Final = "By id"
UNKNOWN: Final = "sha256:" + "0" * 64
MODEL: Final = model()
REQUEST: Final = gaussian_request()


class Held(BaseModel):
    """A project with one signal and one stored fit of it.

    Attributes:
        root (Path): Its folder.
        signal (str): The id of the signal, which has a condition and a note.
        result (str): The id of the fit, made with settings that are not the defaults.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    root: Path
    signal: str
    result: str

    def open(self) -> ProjectSession:
        """Open the project as another process would.

        Returns:
            ProjectSession: A session that holds nothing yet.
        """
        return open_project(self.root, policy=PathPolicy.STRICT)


def _signal() -> RawSignal:
    data = REQUEST.data
    return RawSignal.model_validate(
        {
            "axis": data.x,
            "values": data.y,
            "sigma": data.sigma,
            "axis_unit": data.axis_unit,
            "value_unit": data.value_unit,
            "source": SOURCE,
            "conditions": (Condition(name="temperature", value=20.0, sigma=0.5, unit="K"),),
            "metadata": Metadata(notes=(Note(text="beam lost once", source="user"),)),
        }
    )


@pytest.fixture(scope="module")
def held(tmp_path_factory: pytest.TempPathFactory) -> Held:
    root = tmp_path_factory.mktemp("by-id") / "project"
    root.mkdir()
    init_project(root)
    session = open_project(root, policy=PathPolicy.STRICT)
    signal = session.store.put(_signal())
    record_labels(session, (signal,), (("iron", 2),), (_signal(),))
    fit = sf.fit(source=signal, model=MODEL, settings=LmSettings(), project=session)
    assert fit.result_id is not None
    sf.commit(target=fit.result_id, project=session)
    return Held(root=root, signal=signal, result=fit.result_id)


def _report(step: ReportBuild, session: ProjectSession | None) -> Report:
    return run_view_step(step, Report, project=session, door="library")


def _inline() -> Report:
    request = REQUEST.model_copy(update={"settings": LmSettings()})
    return ReportBuild(request=request, title=TITLE).run()


def _by_signal(source: str) -> ReportBuild:
    return ReportBuild(source=source, model=MODEL, settings=LmSettings(), title=TITLE)


def test_a_report_by_id_holds_the_numbers_of_the_inline_one(held: Held) -> None:
    inline = _inline()
    signal = _report(_by_signal(held.signal), held.open())
    fitted = _report(ReportBuild(target=held.result, title=TITLE), held.open())
    for report in (signal, fitted):
        assert report.parameters == inline.parameters
        assert report.statistics == inline.statistics
        assert report.warnings == inline.warnings
        assert report.provenance == inline.provenance
    assert content_digest(signal) == content_digest(fitted)


def test_a_report_by_id_names_the_conditions_the_result_and_the_notes(held: Held) -> None:
    report = _report(ReportBuild(target=held.result, title=TITLE), held.open())
    assert [(row.name, row.provenance) for row in report.conditions] == [
        ("temperature", held.result)
    ]
    assert [note.text for note in report.notes] == ["beam lost once"]
    assert _inline().conditions == _inline().notes == ()


def test_a_report_by_id_names_the_data_file_and_the_line_shapes(held: Held) -> None:
    session = open_project(held.root, policy=PathPolicy.LOCATE)
    report = sf.build_report(target=held.result, title="My own title", project=session)
    assert report.fitted is not None
    assert report.fitted.files == (SOURCE.path,)
    shapes = [(line.id, line.kind) for line in report.fitted.components]
    assert shapes == [(component.id, component.kind) for component in MODEL.components]
    written = report.model_dump_json()
    assert Report.model_validate_json(written) == report
    shown = str(report)
    assert f"| data file | {SOURCE.path} |" in shown
    assert all(f"| {name} | {kind} |" in shown for name, kind in shapes)
    without = report.model_copy(update={"fitted": None})
    assert "fitted" not in json.loads(without.model_dump_json())
    assert "Data and model" not in str(without)


def test_a_report_of_the_numbers_alone_names_no_file() -> None:
    report = sf.build_report(request=REQUEST, title=TITLE)
    assert report.fitted is None
    assert "fitted" not in json.loads(report.model_dump_json())


def test_a_signal_is_named_by_its_label_and_fitted_with_the_default_settings(held: Held) -> None:
    by_label = _report(ReportBuild(source="iron", model=MODEL, title=TITLE), held.open())
    default = ReportBuild(request=REQUEST, title=TITLE).run()
    assert by_label.provenance == default.provenance
    with pytest.raises(UnknownLabelError, match="the labels are: 'iron'"):
        _report(ReportBuild(source="cobalt", model=MODEL, title=TITLE), held.open())


@pytest.mark.parametrize(
    ("request_", "source", "target", "with_model", "with_settings"),
    list(itertools.product([False, True], repeat=5)),
)
def test_exactly_one_way_is_accepted(
    *, request_: bool, source: bool, target: bool, with_model: bool, with_settings: bool
) -> None:
    """Every combination of the five fields that name the fit.

    ===========  ==========  ============  =========================================
    one way      ``model``   ``settings``  effect
    ===========  ==========  ============  =========================================
    ``source``   given       any           accepted
    ``source``   left out    any           refused: it needs a model
    other        left out    left out      accepted
    other        otherwise                 refused: they go with ``source`` only
    none, many   any         any           refused: give exactly one
    ===========  ==========  ============  =========================================
    """
    ways = sum((request_, source, target))

    def build() -> ReportBuild:
        return ReportBuild(
            request=REQUEST if request_ else None,
            source=UNKNOWN if source else None,
            target=UNKNOWN if target else None,
            model=MODEL if with_model else None,
            settings=LmSettings() if with_settings else None,
            title=TITLE,
        )

    if ways != 1:
        problem = "give exactly one of request, source and target"
    elif source and not with_model:
        problem = "it needs a model"
    elif not source and (with_model or with_settings):
        problem = "go with source only"
    else:
        assert build().title == TITLE
        return
    with pytest.raises(ValidationError, match=problem):
        build()


@pytest.mark.parametrize(
    ("way", "kind", "problem"),
    [
        ("source", "nothing", "the project has no signal"),
        ("target", "nothing", "the project has no result"),
        ("source", "result", "is a modelled_result, not a signal"),
        ("target", "signal", "is a signal, not a fit result"),
    ],
)
def test_an_unknown_id_and_one_of_the_wrong_kind_are_refused(
    held: Held, way: Literal["source", "target"], kind: str, problem: str
) -> None:
    named = {"nothing": UNKNOWN, "result": held.result, "signal": held.signal}[kind]
    step = _by_signal(named) if way == "source" else ReportBuild(target=named, title=TITLE)
    with pytest.raises(ReportError, match=problem) as refused:
        _report(step, held.open())
    assert named in refused.value.problem


def test_a_result_of_no_recorded_fit_is_refused(tmp_path: Path) -> None:
    """A joint fit has several signals, and a result built in Python has no kept step."""
    project = make_project(tmp_path)
    session = open_project(project.root, policy=PathPolicy.STRICT)
    joint = sf.joint(
        sources=(content_hash(project.raw), content_hash(project.prepared)),
        model=project.fit_raw.result.request.model,
        project=session,
    )
    assert joint.result_id is not None
    refusals = {
        content_hash(project.fit_raw.stored): "fit of one signal with a recorded step",
        joint.result_id: "is a joint fit, and there is no report of a joint fit yet",
    }
    for target, refusal in refusals.items():
        with pytest.raises(ReportError, match=refusal):
            _report(ReportBuild(target=target, title=TITLE), session)


@pytest.mark.parametrize("step", [_by_signal(UNKNOWN), ReportBuild(target=UNKNOWN, title=TITLE)])
def test_an_id_needs_a_project(step: ReportBuild) -> None:
    with pytest.raises(ProjectBindingError, match="needs the project that holds it"):
        _report(step, None)


def test_a_recorded_fit_that_is_not_stored_is_reported(tmp_path: Path) -> None:
    """The fit step was committed in one process; another one reports its result."""
    root = tmp_path / "project"
    root.mkdir()
    init_project(root)
    first = open_project(root, policy=PathPolicy.STRICT)
    step = Fit(source=first.store.put(_signal()), model=MODEL, profile=(CENTER,))
    approval = HumanApproval(preview_digest=None)
    commit_step(step, approval=approval, project=first, gate=None, door="library")
    (line,) = first.operations.entries()
    (target,) = line.result_ids
    second = open_project(root, policy=PathPolicy.STRICT)
    assert not second.store.contains(target)
    report = _report(ReportBuild(target=target, title=TITLE), second)
    assert report.parameters == ReportBuild(request=REQUEST, title=TITLE).run().parameters


def test_a_report_of_a_profiled_result_says_that_the_intervals_are_not_in_it(held: Held) -> None:
    """The stored intervals are named, not computed again and not left out in silence."""
    session = held.open()
    plain = sf.fit(source=held.signal, model=MODEL, project=session)
    fitted = sf.fit(source=held.signal, model=MODEL, profile=(CENTER,), project=session)
    reports = []
    for made in (plain, fitted):
        assert made.result_id is not None
        sf.commit(target=made.result_id, project=session)
        reports.append(_report(ReportBuild(target=made.result_id, title=TITLE), held.open()))
    without, report = reports
    assert report.warnings[:-1] == without.warnings
    warning = report.warnings[-1]
    assert warning.kind == "profile_intervals_not_shown"
    assert CENTER in warning.message
    assert str(fitted.result_id) in warning.message
    assert report.parameters == without.parameters


@pytest.mark.parametrize("name", ["trf", "lm"])
def test_a_result_an_older_calculation_made_is_refused_by_name(
    tmp_path: Path, name: alpha.FitName
) -> None:
    """A project of an alpha release opens; its fit would not give the stored numbers now."""
    session = alpha._unpacked(tmp_path)  # noqa: SLF001  the one unpacker of that project
    step = ReportBuild(target=alpha._PARENT.fits[name], title=TITLE)  # noqa: SLF001  as above
    with pytest.raises(LineageError, match="made with an earlier calculation") as refused:
        _report(step, session)
    assert "what is stored stays readable" in refused.value.next_step


def test_a_result_with_other_numbers_than_its_fit_gives_is_refused(held: Held) -> None:
    session = held.open()
    stored = session.fetch(held.result)
    assert isinstance(stored, ModelledResult)
    first, *others = stored.parameters
    moved = first.model_copy(update={"value": math.nextafter(first.value, math.inf)})
    other = ModelledResult.model_validate(dict(stored) | {"parameters": (moved, *others)})
    session.replace_workspace(session.workspace.with_document(other))
    with pytest.raises(ReportError, match="is not the one the stored result was made from"):
        _report(ReportBuild(target=content_hash(other), title=TITLE), session)


def _cli(capsys: pytest.CaptureFixture[str], held: Held, *options: str) -> Report:
    args = ["report", "build-report", "--title", TITLE, *options]
    code = run_cli(app, [*args, "--project", str(held.root), "--json"])
    captured = capsys.readouterr()
    assert (code, captured.err) == (codes.OK, "")
    return Report.model_validate_json(captured.out)


@pytest.mark.parametrize("mode", ["legacy", "auto"])
def test_every_door_takes_both_ids(
    capsys: pytest.CaptureFixture[str], held: Held, mode: Literal["legacy", "auto"]
) -> None:
    chosen = {
        "model": MODEL.model_dump(mode="json"),
        "settings": LmSettings().model_dump(mode="json"),
    }

    async def session() -> list[Report]:
        async with Client(build_server(project=held.open()), mode=mode) as client:
            answers = [
                await client.call_tool("report_build_report", {"step": {**way, "title": TITLE}})
                for way in ({"source": held.signal, **chosen}, {"target": held.result})
            ]
            both = {"source": held.signal, "target": held.result, **chosen, "title": TITLE}
            with pytest.raises(ToolError, match="give exactly one of request, source and target"):
                await client.call_tool("report_build_report", {"step": both})
        return [Report.model_validate(answer.structured_content) for answer in answers]

    pairs = [f"--{name}={json.dumps(value)}" for name, value in chosen.items()]
    reports = asyncio.run(session())
    capsys.readouterr()  # the server logs the refused call
    reports += [
        _cli(capsys, held, f'--source="{held.signal}"', *pairs),
        _cli(capsys, held, f'--target="{held.result}"'),
        sf.build_report(target=held.result, title=TITLE, project=held.open()),
    ]
    assert len({content_digest(report) for report in reports}) == 1
    assert [report.door.door for report in reports] == ["mcp", "mcp", "cli", "cli", "notebook"]
